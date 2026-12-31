"""Frozen features from locally cached encoders. Usage: extract_features.py <dir> <dataset> ; resumable per encoder."""
import sys, os, time, torch, timm, numpy as np, pandas as pd
from PIL import Image; from torch.utils.data import Dataset, DataLoader
if __name__ == '__main__': root, ds = sys.argv[1:3]; o = f'{root}/data/processed/{ds}'; os.makedirs(o + '/feat', exist_ok=True)
E = {'convnext': 'convnext_tiny.in12k_ft_in1k', 'swinv2': 'swinv2_tiny_window8_256.ms_in1k', 'effnetv2': 'tf_efficientnetv2_s.in21k_ft_in1k', 'resnet50': 'resnet50.a1_in1k', 'densenet121': 'densenet121.ra_in1k', 'biomedclip': None}
if __name__ == '__main__': ids = pd.read_csv(f'{o}/images.csv').img.tolist()
class DS(Dataset):
    def __init__(s, t): s.t = t; s.f = [f'{o}/img/{i}.jpg' for i in ids]
    def __len__(s): return len(s.f)
    def __getitem__(s, i): return s.t(Image.open(s.f[i]).convert('RGB'))
def build(k):
    if k != 'biomedclip':
        m = timm.create_model(E[k], pretrained=True, num_classes=0); c = timm.data.resolve_model_data_config(m); c['crop_pct'] = 1.0; c['crop_mode'] = 'squash'; return m, timm.data.create_transform(**c)
    from huggingface_hub import hf_hub_download
    s = torch.load(hf_hub_download('microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224', 'open_clip_pytorch_model.bin'), map_location='cpu', weights_only=True)
    m = timm.create_model('vit_base_patch16_224', num_classes=0); m.load_state_dict({a[13:]: b for a, b in s.items() if a.startswith('visual.trunk.')}, strict=True)
    from timm.data import create_transform; return m, create_transform((3, 224, 224), crop_pct=1.0, crop_mode='squash', interpolation='bicubic', mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
if __name__ == '__main__':
    for k in E:
        f = f'{o}/feat/{k}.npy'
        if os.path.exists(f): continue
        t0 = time.time()
        try: m, t = build(k)
        except Exception as e: print(k, 'FAILED', repr(e)[:300], flush=True); continue
        m = m.eval().cuda(); r = []
        with torch.inference_mode(), torch.autocast('cuda'):
            for x in DataLoader(DS(t), 64, num_workers=6, pin_memory=True): r.append((m(x.cuda()) + m(x.cuda().flip(-1))).float().cpu().numpy() / 2)
        np.save(f, np.concatenate(r)); print(k, np.concatenate(r).shape, round(time.time() - t0), 's', flush=True); del m; torch.cuda.empty_cache()
