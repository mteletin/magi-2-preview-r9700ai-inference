"""Per-denoising-step FLOP model for MAGI-2 preview, from tensor shapes read in the checkpoint
(see SOURCES.md). Pure arithmetic, no GPU. Token counts rest on ASSUMPTIONS flagged below.
Rates are relative peak rates (BF16=1, INT8=2 per AMD spec); real efficiency is unmeasured."""
import sys
H=3072; L=40; MM=(0,1,38,39); NMOE=36
HEADS=12; EXP_PER_HEAD=256; TOPK=6; DH=256; DEXP=1280
SHARED=1280; MODSHARED=1280; DENSE_INT=8192; ATT_D=3072  # 24 heads x 128

def macs_per_token():
    attn_lin = H*9216 + 3072*H                      # qkv + proj (one modality copy per token)
    routed   = HEADS*TOPK*3*DH*DEXP                  # gate, up, down per selected expert
    shared   = H*2*SHARED + SHARED*H                 # shared expert fc1+fc2
    modsh    = H*2*MODSHARED + MODSHARED*H           # modality-specific shared expert
    splitmerge = 2*H*H
    dense_mlp = H*2*DENSE_INT + DENSE_INT*H          # layers 0,1,38,39
    return dict(attn_lin=attn_lin, routed=routed, shared=shared+modsh, splitmerge=splitmerge, dense_mlp=dense_mlp)

def step_flops(S):
    m=macs_per_token(); f={}
    f['attn_linear'] = 2*m['attn_lin']*L*S
    f['routed_experts'] = 2*m['routed']*NMOE*S
    f['shared+modality_shared'] = 2*m['shared']*NMOE*S
    f['split/merge'] = 2*m['splitmerge']*NMOE*S
    f['dense_mlp(4 layers)'] = 2*m['dense_mlp']*len(MM)*S
    f['attention_QK'] = 2*S*S*ATT_D*L
    f['attention_PV'] = 2*S*S*ATT_D*L
    return f

def video_tokens(w,h,frames):
    # ASSUMPTION: Wan2.2-style VAE, 16x16 spatial, 4x temporal, patch 1 (video_in_channels=48)
    t=(frames-1)//4+1
    return t*(w//16)*(h//16)

def report(name,w,h,frames,audio=250,text=512):
    S=video_tokens(w,h,frames)+audio+text
    f=step_flops(S); tot=sum(f.values())
    print(f"\n### {name}: {w}x{h}, {frames} frames -> S={S} tokens; {tot/1e12:.0f} TFLOP / step / forward")
    for k,v in f.items(): print(f"  {k:26s} {v/1e12:8.1f} TFLOP  {100*v/tot:5.1f}%")
    lin_other = f['attn_linear']+f['shared+modality_shared']+f['split/merge']+f['dense_mlp(4 layers)']
    ex=f['routed_experts']; att=f['attention_QK']+f['attention_PV']
    # time in units of 1 TFLOP at BF16 peak. INT8 rate r8 (2.0 ideal, 1.5 pessimistic)
    def t(experts_mode,att_mode,r8):
        te = {'bf16_hilo':2*ex,'int8':ex/r8,'bf16':ex}[experts_mode]
        ta = {'bf16':att,'sageint8_qk':f['attention_QK']/r8+f['attention_PV']}[att_mode]
        return te + ta + lin_other/r8     # dense linears already INT8 (W8A8) in the fork
    base=t('bf16_hilo','bf16',2.0)
    print("  relative step time (as-coded = 1.00):")
    for r8 in (2.0,1.5):
        print(f"   INT8 rate {r8}x BF16:")
        for em in ('bf16_hilo','bf16','int8'):
            for am in ('bf16','sageint8_qk'):
                b=t('bf16_hilo','bf16',r8)
                print(f"     experts={em:9s} attention={am:12s} -> {t(em,am,r8)/b:5.2f}")
    print(f"  (note: if dense linears were NOT really W8A8 they'd cost 2x more than shown)")

if __name__=="__main__":
    m=macs_per_token(); print("MACs/token/layer:",{k:f"{v/1e6:.1f}M" for k,v in m.items()})
    report("272p",448,256,125); report("480p",640,480,125); report("720p",1280,720,125)
