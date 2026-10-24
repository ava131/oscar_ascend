// Archive #126/#145/#164; D.4 reviewed: exact-window reverse cast only.
// Verify all finite BF16 bit patterns against the actual SDK conversion.
// No performance, NPU or graph acceptance; no production/frozen code changes.
#include "tikicpulib.h"
#include "../../kernels/attention_bf16_cast.h"
#include <cstdint>
#include <cstring>
#include <iostream>
using namespace AscendC;
using namespace oscar_ascend_device;
extern "C" __global__ __aicore__ void roundtrip(GM_ADDR input, GM_ADDR output) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> b,f,r;
  pipe.InitBuffer(b,512);pipe.InitBuffer(f,1024);pipe.InitBuffer(r,512);
  auto in=b.Get<bfloat16_t>();auto fp=f.Get<float>();auto out=r.Get<bfloat16_t>();
  GlobalTensor<bfloat16_t> src,dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
  for(int offset=0;offset<65536;offset+=256) {
    DataCopy(in,src[offset],256);Fence<HardEvent::MTE2_V>();
    Cast(fp,in,RoundMode::CAST_NONE,256);PipeBarrier<PIPE_V>();
    oscar_bf16::CastRne(out,fp,256);Fence<HardEvent::V_MTE3>();
    DataCopy(dst[offset],out,256);Fence<HardEvent::MTE3_V>();
    Fence<HardEvent::V_MTE2>();
  }
}
int main() {
  auto* input=static_cast<uint8_t*>(GmAlloc(65536*2));
  auto* output=static_cast<uint8_t*>(GmAlloc(65536*2));
  if(!input||!output)return 2;
  for(int i=0;i<65536;++i) {uint16_t v=i;std::memcpy(input+2*i,&v,2);}
  std::memset(output,0x85,65536*2);
  SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(roundtrip,1,input,output);
  int finite=0,mismatches=0;
  for(int i=0;i<65536;++i) {
    if((i&0x7f80)==0x7f80)continue;
    ++finite;uint16_t actual;std::memcpy(&actual,output+2*i,2);
    if(actual!=i) {if(mismatches<8)std::cerr<<"mismatch "<<i<<" -> "<<actual<<"\n";++mismatches;}
  }
  GmFree(input);GmFree(output);
  std::cout<<"{\"finite_patterns\":"<<finite<<",\"mismatches\":"<<mismatches<<"}\n";
  return mismatches?1:0;
}
