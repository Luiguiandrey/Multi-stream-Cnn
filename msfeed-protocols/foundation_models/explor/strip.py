import torch, gc, os
CK = "/projects/oga96/cti99/fm_ckpt"
for tag in ["checkpoint_ViT-L_pretrain_fmow_rgb",
            "checkpoint_ViT-L_pretrain_fmow_sentinel"]:
    src = f"{CK}/{tag}/{tag}.pth"
    dst = f"{CK}/{tag}_modelonly.pth"
    print("="*70); print(tag, flush=True)
    ck = torch.load(src, map_location="cpu", weights_only=False)
    print("top-level:", list(ck.keys()), flush=True)
    if "args" in ck:
        a = ck["args"]
        for k in ["input_size","patch_size","model","model_type","in_chans",
                  "nb_classes","grouped_bands","dropped_bands","spatial_mask"]:
            if hasattr(a, k):
                print("   args.%-15s = %s" % (k, getattr(a, k)))
    sd = ck["model"]
    print("n tensors:", len(sd))
    for k in sd:
        if any(s in k for s in ["patch_embed","pos_embed","channel_embed","cls_token"]):
            print("   %-52s %s" % (k, tuple(sd[k].shape)))
    torch.save({"model": sd}, dst)
    print("saved %s  %.0f MB" % (dst, os.path.getsize(dst)/1e6), flush=True)
    del ck, sd; gc.collect()
