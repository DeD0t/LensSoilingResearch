"""Procedural fixed-in-camera alpha fields and stage-1 image formation model."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter

@dataclass(frozen=True)
class Field:
    alpha: np.ndarray
    texture: np.ndarray
    kappa: float
    sigma: float
    target_bin: int
    seed: int
    count: int

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x/12.92, ((x+0.055)/1.055)**2.4).astype(np.float32)

def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), 0, 1)
    return np.where(x <= 0.0031308, 12.92*x, 1.055*x**(1/2.4)-0.055).astype(np.float32)

def mask_from_alpha(alpha: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(alpha) >= threshold).astype(np.uint8)*255

def union_alpha(fields: list[np.ndarray]) -> np.ndarray:
    if not fields:
        raise ValueError("At least one field required")
    result = np.ones_like(fields[0], dtype=np.float32)
    for a in fields:
        result *= 1-np.asarray(a, dtype=np.float32)
    return np.clip(1-result, 0, 1).astype(np.float32)

def form_linear(x: np.ndarray, field: Field) -> np.ndarray:
    """Y=(1-A)X + A[(1-kappa)G*X+kappa D]; RGB channels are not blurred together."""
    x = np.asarray(x, dtype=np.float32)
    a = field.alpha[..., None]
    if x.shape != field.texture.shape or x.shape[:2] != field.alpha.shape:
        raise ValueError("Incompatible field/image geometry")
    if field.sigma == 0:
        blur = x
    else:
        blur = gaussian_filter(x, sigma=(field.sigma,field.sigma,0),
                               mode="reflect", truncate=4.0)
    y = (1-a)*x + a*((1-field.kappa)*blur + field.kappa*field.texture)
    return np.clip(y,0,1).astype(np.float32)

def render_rgb8(x: np.ndarray, field: Field) -> np.ndarray:
    if x.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB input")
    if not np.any(field.alpha):
        return x.copy()
    y = form_linear(srgb_to_linear(x.astype(np.float32)/255), field)
    return np.rint(linear_to_srgb(y)*255).astype(np.uint8)

def clean_field(h: int, w: int, seed: int) -> Field:
    return Field(np.zeros((h,w),np.float32),np.zeros((h,w,3),np.float32),
                 0.0,0.0,-1,seed,0)

def _smoothstep(z):
    z=np.clip(z,0,1)
    return z*z*(3-2*z)

def generate_field(config: dict, variant: str, seed: int, target_bin: int) -> Field:
    h,w=config["height"],config["width"]
    if variant=="clean":
        return clean_field(h,w,seed)
    if variant not in ("opaque","semi"):
        raise ValueError(variant)
    c=config["contamination"]
    lo,hi=c["coverage_bins"][target_bin]
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    area=h*w
    settings=c[variant]
    for _ in range(c["max_attempts"]):
        desired=float(rng.uniform(lo,hi))
        count=int(rng.integers(1,5))
        # Radius adjusted to desired total area; actual mask checked after overlaps/crops.
        radius=np.sqrt(desired*area/(np.pi*count))
        layers=[]
        for _j in range(count):
            cx,cy=rng.uniform(0,w-1),rng.uniform(0,h-1)
            aspect=float(rng.uniform(0.42,1.8))
            rx=radius*np.sqrt(aspect)*rng.uniform(0.75,1.25)
            ry=radius/np.sqrt(aspect)*rng.uniform(0.75,1.25)
            theta=rng.uniform(0,2*np.pi)
            dx,dy=xx-cx,yy-cy
            u=(np.cos(theta)*dx+np.sin(theta)*dy)/rx
            v=(-np.sin(theta)*dx+np.cos(theta)*dy)/ry
            phi=np.arctan2(v,u)
            boundary=np.ones_like(phi)
            for j in (2,3,5,7):
                boundary += rng.uniform(0.025,0.12)*np.sin(j*phi+rng.uniform(0,2*np.pi))
            radial=np.sqrt(u*u+v*v)/np.maximum(boundary,0.5)
            feather=float(rng.uniform(0.10,0.40 if variant=="semi" else 0.25))
            a=float(rng.uniform(*settings["peak_alpha"]))*_smoothstep((1+feather-radial)/(2*feather))
            texture_noise=gaussian_filter(rng.normal(0,1,(h,w)).astype(np.float32),2,mode="reflect")
            texture_noise /= max(float(texture_noise.std()),1e-6)
            a *= np.clip(0.95+0.07*texture_noise,0.65,1.0)
            a=gaussian_filter(a, rng.uniform(.6,2.4),mode="reflect")
            layers.append(np.clip(a,0,1).astype(np.float32))
        a=union_alpha(layers)
        cov=float(np.mean(a>=config["alpha_threshold"]))
        if lo<=cov<=hi:
            # Texture colors interpreted as sRGB and then linearized.
            palette=np.array([[65,49,38],[117,91,67],[45,45,43],[150,142,126],
                              [77,82,70],[194,182,155]],dtype=np.float32)/255
            base=palette[int(rng.integers(len(palette)))]
            coarse=gaussian_filter(rng.normal(0,1,(h,w)).astype(np.float32),
                                   rng.uniform(2,7),mode="reflect")
            coarse/=max(float(coarse.std()),1e-6)
            fine=rng.normal(0,0.025,(h,w)).astype(np.float32)
            tex=np.clip(base[None,None,:]+(0.055*coarse+fine)[...,None],0,1)
            D=srgb_to_linear(tex)
            kappa=float(rng.uniform(*settings["kappa"]))
            sigma=float(rng.uniform(*settings["sigma"]))
            return Field(a,D,kappa,sigma,target_bin,seed,count)
    raise RuntimeError(f"Cannot generate {variant} field for target bin {target_bin}, seed={seed}")

def save_field(path, f: Field):
    np.savez_compressed(path,alpha=f.alpha,texture=f.texture,kappa=np.float64(f.kappa),
                        sigma=np.float64(f.sigma),target_bin=np.int32(f.target_bin),
                        seed=np.uint64(f.seed),count=np.int32(f.count))

def load_field(path) -> Field:
    with np.load(path,allow_pickle=False) as d:
        return Field(d["alpha"],d["texture"],float(d["kappa"]),float(d["sigma"]),
                     int(d["target_bin"]),int(d["seed"]),int(d["count"]))
