#pragma once
// Synchronous positional reads and writes; the owner supplies temporary files.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "team.hpp"
#include "direct.hpp"

namespace septum_stream {
using std::min;
using std::max;

using Team=septum_mt::Team;
using I=int32_t;
using L=int64_t;
using U=uint32_t;
using B=uint8_t;
using F=float;
using D=double;
inline void require(bool ok,const char* msg){if(!ok)throw std::invalid_argument(msg);}
inline void system_error(){throw std::runtime_error("short read, short write or unavailable storage");}

struct Files {
    vector<struct stat> files;
    void check(int fd,L bytes){
        struct stat v{};
        require(fd>=0 && bytes>=0 && !::fstat(fd,&v) && S_ISREG(v.st_mode) && v.st_size==bytes,
                "expected a regular file of the declared length");
        for(const auto& u:files)require(u.st_dev!=v.st_dev || u.st_ino!=v.st_ino,"file alias");
        files.push_back(v);
    }
};
inline void write_bytes(int fd,const void* data,L size,L offset){
    const auto* start=static_cast<const char*>(data);
    for(;size>0;){
        auto n=::pwrite(fd,start,static_cast<size_t>(size),offset);
        if(n<0&&errno==EINTR)continue;
        if(n<=0)system_error();
        start+=n;size-=n;offset+=n;
    }
}

inline void evict_clean(int fd, L offset, L length) noexcept {
#ifdef __linux__
    if (fd >= 0 && offset >= 0 && length >= 0) {
        (void)::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(length), POSIX_FADV_DONTNEED);
    }
#else
    (void)fd; (void)offset; (void)length;
#endif
}
inline void punch_dead_extent(int fd, L start, L end) noexcept {
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
    if (fd >= 0 && end - start >= (1LL << 20)) {
        const L pg = max<L>(4096, static_cast<L>(::sysconf(_SC_PAGESIZE)));
        const L lo = (start + pg - 1) & ~(pg - 1);
        const L hi = end & ~(pg - 1);
        if (hi > lo) {
            (void)::fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(lo), static_cast<off_t>(hi - lo));
        }
    }
#else
    (void)fd; (void)start; (void)end;
#endif
}
inline void read_bytes(int fd,void* data,L size,L offset){
    auto* start=static_cast<char*>(data);
    for(;size>0;){
        auto n=::pread(fd,start,static_cast<size_t>(size),offset);
        if(n<0&&errno==EINTR)continue;
        if(n<=0)system_error();
        start+=n;size-=n;offset+=n;
    }
}

template<class T>inline void put(int fd,const T* x,L len,L at){
    write_bytes(fd,x,len*L(sizeof(T)),at*L(sizeof(T)));
}
template<class T>inline void get(int fd,T* x,L len,L at){
    read_bytes(fd,x,len*L(sizeof(T)),at*L(sizeof(T)));
}

// Append-only pages. Offsets, not C++ object addresses, are the references.
// The memory prefix may end inside a record. A page is read only after its
// writer has finished. A single owner allocates the disjoint file extents.
struct Spool {
    const int fd;
    const L base,limit;
    Raw<char> prefix;
    std::atomic<L> size{0};
    mutable std::atomic<L> fetched{0};
    Spool(int file,L start,L memory):fd(file),base(start),limit(memory),prefix(local_array<char>(size_t(limit))){}
    L bytes()const{return max<L>(0,size.load(std::memory_order_relaxed)-limit);}
    L next()const{return base+bytes();}
    L append(const void* data,L bytes){
        require(bytes>=0,"negative append size");
        const L at=size.fetch_add(bytes,std::memory_order_relaxed);
        const L keep=std::clamp<L>(limit-at,0,bytes);
        if(keep>0)std::memcpy(prefix.get()+at,data,size_t(keep));
        if(bytes>keep)write_bytes(fd,static_cast<const char*>(data)+keep,bytes-keep,base+at+keep-limit);
        return at;
    }
    void load(void* dst,L bytes,L at)const{
        require(at>=0&&bytes>=0&&at<=size.load(std::memory_order_relaxed)-bytes,"bad spill reference");
        L keep=std::clamp<L>(limit-at,0,bytes);
        if(keep>0)std::memcpy(dst,prefix.get()+at,size_t(keep));
        if(bytes>keep){
            read_bytes(fd,static_cast<char*>(dst)+keep,bytes-keep,base+at+keep-limit);
            fetched.fetch_add(bytes-keep,std::memory_order_relaxed);
        }
    }
};

// The ordered bits distinguish the sign of zero. This is the same total
// order as a stable sign-folding radix pass on a finite IEEE coordinate.
template<class T>using Key=std::conditional_t<sizeof(T)==8,uint64_t,uint32_t>;
template<class T>inline Key<T> key(T x)noexcept{
    using W=Key<T>;
    constexpr W sign=W(1)<<(8*sizeof(W)-1);
    W v=std::bit_cast<W>(x);
    return v^((v&sign)?~W(0):sign);
}
template<class T>inline T value(Key<T> x)noexcept{
    using W=Key<T>;
    constexpr W sign=W(1)<<(8*sizeof(W)-1);
    return std::bit_cast<T>(W(x^((x&sign)?sign:~W(0))));
}

// Stable bytewise sort. Each worker's input slice follows all earlier
// slices within each bin, including in a pass with many equal records.
template<class W>void order(W* x,W* tmp,L n,Team* pool){
    static_assert(std::is_unsigned_v<W>);
    constexpr int bins=256;
    const int nt=pool?pool->size():1;
    vector<L> pos(bins*nt);
    auto each=[&](auto fn){if(pool)pool->each(n,fn);else if(n)fn(0,n,0);};
    for(unsigned b=0;b<sizeof(W)*8;b+=8){
        auto digit=[b](W w){return int((w>>b)&255);};
        each([&](L lo,L hi,int k){
            L* p=pos.data()+bins*k;
            for(L j=lo;j<hi;++j)++p[digit(x[j])];
        });
        L m=0;
        for(int j=0;j<bins;++j)for(int k=0;k<nt;++k){
            L& v=pos[bins*k+j];const L off=m;m+=v;v=off;
        }
        require(m==n,"radix count");
        each([&](L lo,L hi,int k){
            L* p=pos.data()+bins*k;
            for(L j=lo;j<hi;++j)tmp[p[digit(x[j])]++]=x[j];
        });
        std::fill(pos.begin(),pos.end(),L(0));
        std::swap(x,tmp);
    }
}
} // namespace septum_stream
