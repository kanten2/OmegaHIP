pub const URL:&str="https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.3/inkling-rdna3-windows-gfx1100.zip";
pub const SHA:&str="e990314c77fdf2b6d1c264f3ab581c49432a168dcff55728bb78c0243ba3f283";
pub const PREFIX:&str="inkling-rdna3-windows-gfx1100/runtime/bin/";
pub const DLLS:&[(&str,&str)]=&[
    ("llama.dll", "44fa44897ea0e0fa4a9c2ca9df7a7452183c3df66441a53312c8df5b4b509b49"),
    ("ggml.dll", "2dcc36ec7bf96f48206679124fe875c2a8f3e86a4c0438ac17bb6fc24122369d"),
    ("ggml-base.dll", "3142d5e5e24a2ae3557f8feeb1388d36ee29ad46ba3338856ba2784a859597ae"),
    ("libomp.dll", "1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40"),
    ("ggml-cpu-haswell.dll", "fb6cbe2fb9ed5fda47b83e7e7ed22e3602bd6b5b29b7478c8857827fbff3063c"),
    ("ggml-cpu-sse42.dll", "ee28850ff8e69d0ab15741695b56c97d3b3927253fb06a9fb2cb7abbc20177b9"),
    ("ggml-cpu-x64.dll", "91ea49353c4aea6d600cb4842e335828f5035fb7521a9e711a2d8bf280967e66"),
    ("nvfp4_hip.dll", "967d81b7d493c1e123a0c7fee510af4634d86f05a124ccfb11db956001977c8c"),
];
