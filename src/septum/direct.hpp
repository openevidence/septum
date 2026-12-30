#pragma once
#include <sys/mman.h>
#include <unistd.h>
#include <memory>
#include <algorithm>
#include <type_traits>
#include <new>
#include <vector>

namespace septum_stream {
// A phase's anonymous scratch is not a reusable machine-wide heap. Any
// complete page belongs to this owner, including on a worker thread.
inline size_t machine_page(){
    static const size_t bytes=[](){long n=::sysconf(_SC_PAGESIZE);if(n<=0)throw std::bad_alloc();return size_t(n);}();
    return bytes;
}
template<class T>struct Local {
    using value_type=T;
    using is_always_equal=std::true_type;
    Local()noexcept=default;
    template<class U>Local(const Local<U>&)noexcept{}
    T* allocate(size_t n){
        if(n>size_t(-1)/sizeof(T))throw std::bad_array_new_length();
        const size_t amount=n*sizeof(T);
        if(amount<machine_page()||alignof(T)>machine_page())return std::allocator<T>().allocate(n);
        void* p=::mmap(nullptr,amount,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(p==MAP_FAILED)throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* ptr,size_t n)noexcept{
        const size_t amount=n*sizeof(T);
        if(amount<machine_page()||alignof(T)>machine_page())std::allocator<T>().deallocate(ptr,n);
        else if(::munmap(ptr,amount)!=0)std::terminate();
    }
    template<class U>bool operator==(const Local<U>&)const noexcept{return true;}
};
template<class T>using vector=std::vector<T,Local<T>>;

template<class T>struct Return {
    size_t n=0;
    void operator()(T* p)const noexcept{Local<T>().deallocate(p,n);}
};
template<class T>using Raw=std::unique_ptr<T[],Return<T>>;
template<class T,bool zero=false>Raw<T> local_array(size_t n){
    static_assert(std::is_trivially_destructible_v<T>);
    auto b=Raw<T>(Local<T>().allocate(n),Return<T>{n});
    if constexpr(zero)std::uninitialized_value_construct_n(b.get(),n);
    else std::uninitialized_default_construct_n(b.get(),n);
    return b;
}
} // namespace septum_stream
