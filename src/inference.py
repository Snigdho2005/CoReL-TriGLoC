"""Reusable inference primitives; callers must supply current-visit clinical data."""
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
import torch

def load_nifti_gan(filepath, shape=(64,64,64)):
    data = nib.load(filepath).get_fdata()
    data = (data-data.min())/(data.max()-data.min()+1e-8)
    return (zoom(data, tuple(t/s for t,s in zip(shape,data.shape)), order=1)*2-1).astype(np.float32)

def classifier_volume(volume, shape=(96,96,64)):
    data = (volume+1)/2
    return zoom(data, tuple(t/s for t,s in zip(shape,data.shape)), order=1).astype(np.float32)

def local_crop(data, shape=(48,48,48)):
    h,w,d = data.shape
    ch,cw,cd = shape
    sh,sw,sd = (h-ch)//2,(w-cw)//2,max(0,(d-cd)//2-4)
    return data[sh:sh+ch,sw:sw+cw,sd:sd+cd].astype(np.float32)

@torch.no_grad()
def ensemble_predict(models, full_img, crop_img, clinical):
    if len(models) != 3:
        raise ValueError("Expected three classifier instances")
    probabilities = []
    for model in models:
        model.eval()
        probabilities.append(model(full_img,crop_img,clinical).softmax(dim=1))
    return torch.stack(probabilities).mean(dim=0)

@torch.no_grad()
def predict_next_visit(generator, models, filepath, clinical, device):
    """clinical: normalized eight-feature tensor aligned to the current MRI visit."""
    generator.eval()
    current = torch.from_numpy(load_nifti_gan(filepath))[None,None].to(device)
    generated = generator(current)[0,0].cpu().numpy()
    full = classifier_volume(generated)
    local = local_crop(full)
    return ensemble_predict(models, torch.from_numpy(full)[None,None].to(device),
                            torch.from_numpy(local)[None,None].to(device),
                            clinical.to(device))
