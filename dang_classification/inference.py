"""Single-image classification interface and optional end-to-end integration."""
from pathlib import Path
import torch
from PIL import Image

from models import build_model, CLASS_NAMES


class CornLeafClassifier:
    def __init__(self, checkpoint, device=None):
        self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        saved=torch.load(checkpoint,map_location=self.device,weights_only=False)
        if tuple(saved["class_names"]) != CLASS_NAMES: raise ValueError("Unexpected checkpoint class order")
        self.model=build_model(saved["model_name"],pretrained=False).to(self.device)
        self.model.load_state_dict(saved["state_dict"]); self.model.eval()
        self.transform=ImageTransform()

    def predict(self, image):
        """Accept a path or PIL image; return label and top-class softmax confidence."""
        if isinstance(image,(str,Path)):
            with Image.open(image) as im: image=im.convert("RGB")
        else: image=image.convert("RGB")
        x=self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode(): probs=self.model(x).softmax(1)[0]
        idx=int(probs.argmax().item())
        return {"disease_label":CLASS_NAMES[idx],"confidence":float(probs[idx].item()),
                "probabilities":{name:float(probs[i].item()) for i,name in enumerate(CLASS_NAMES)}}


class ImageTransform:
    """Match Cường's 224px ImageNet-normalized classification preprocessing."""
    def __init__(self):
        from torchvision import transforms
        self.transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
            transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
    def __call__(self,image): return self.transform(image)


def integrated_predict(image, classifier, segmenter=None, pathogen_map=None):
    """Combine classification with a supplied segmentation callable.

    A segmenter, when supplied, must accept the original PIL RGB image and
    return a 2D mask encoded as 0=background, 1=healthy leaf, 2=diseased.
    Pathogen values are looked up only from an explicitly supplied map.
    """
    if isinstance(image,(str,Path)):
        with Image.open(image) as im: image=im.convert("RGB")
    else: image=image.convert("RGB")
    result=classifier.predict(image)
    result["pathogen"]=(pathogen_map or {}).get(result["disease_label"],"Unknown / chưa xác minh")
    result["segmentation_mask"]=None; result["diseased_area_ratio"]=None
    if segmenter is not None:
        mask=segmenter(image)
        if not isinstance(mask,torch.Tensor): mask=torch.as_tensor(mask)
        if mask.ndim!=2: raise ValueError("Segmentation mask must be a 2D class map")
        if torch.any((mask<0)|(mask>2)): raise ValueError("Mask values must be 0, 1, or 2")
        leaf=int(((mask==1)|(mask==2)).sum().item()); diseased=int((mask==2).sum().item())
        result["segmentation_mask"]=mask.cpu().numpy()
        result["diseased_area_ratio"]=diseased/leaf if leaf else None
    return result
