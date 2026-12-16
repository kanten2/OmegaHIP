pub const URL:&str="https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.3/inkling-rdna3-windows-gfx1100.zip";
pub const SHA:&str="e990314c77fdf2b6d1c264f3ab581c49432a168dcff55728bb78c0243ba3f283";
pub const PREFIX:&str="inkling-rdna3-windows-gfx1100/runtime/bin/";
pub const DLLS:&[(&str,&str,usize)]=&[
    ("llama.dll", "44fa44897ea0e0fa4a9c2ca9df7a7452183c3df66441a53312c8df5b4b509b49", 4202496),
    ("ggml.dll", "2dcc36ec7bf96f48206679124fe875c2a8f3e86a4c0438ac17bb6fc24122369d", 78848),
    ("ggml-base.dll", "3142d5e5e24a2ae3557f8feeb1388d36ee29ad46ba3338856ba2784a859597ae", 840704),
    ("libomp.dll", "1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40", 856064),
    ("ggml-cpu-haswell.dll", "fb6cbe2fb9ed5fda47b83e7e7ed22e3602bd6b5b29b7478c8857827fbff3063c", 1503232),
    ("ggml-cpu-sse42.dll", "ee28850ff8e69d0ab15741695b56c97d3b3927253fb06a9fb2cb7abbc20177b9", 963584),
    ("ggml-cpu-x64.dll", "91ea49353c4aea6d600cb4842e335828f5035fb7521a9e711a2d8bf280967e66", 956928),
    ("nvfp4_hip.dll", "967d81b7d493c1e123a0c7fee510af4634d86f05a124ccfb11db956001977c8c", 739328),
];

pub const AMD_URL:&str="https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0-py3-none-win_amd64.whl";
pub const AMD_BYTES:u64=758_050_981;
pub const AMD_SHA:&str="066195cb0f7df02e6009facb17652dd992d13fae44d87652e5ab928d5b4f0851";
pub const AMD_PREFIX:&str="_rocm_sdk_core/bin/";
pub const AMD_DLLS:&[(&str,&str,usize)]=&[
    ("amdhip64_7.dll", "546fb3d6e2d2194a9526fb94ec2fd3aa5b92a48a7595f04efece80162047ef69", 16555520),
    ("amd_comgr.dll", "213db0bedaa07027ce136ba1797299a2b0cfa2c6bb33584ce3861be8be067937", 121750016),
    ("rocm_kpack.dll", "97b59ca4e7b5edfcda72d66c5b6643f557168b3c60091cf5c6fe9bb226597bf1", 181248),
];
