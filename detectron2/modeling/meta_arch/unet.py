import torch
from torch import nn
import math
import torch.nn.functional as F
import warnings

# 忽略所有警告
warnings.filterwarnings("ignore")

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings
            

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):return val
    return d() if callable(d) else d

def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)

def Conv(in_channels, out_channels, stride = 1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride = stride),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )

class Up(nn.Module):

    def __init__(self, in_channels, out_channels, bilinear=True, t = True):
        super().__init__()
        
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = nn.Sequential(
                Conv(in_channels,out_channels),
                Conv(out_channels,out_channels),)
        self.t = t
        if self.t:
            self.block_time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(512 * 2, out_channels * 2))
            

    def forward(self, x1, x2,t_emb, num_actives):
        x1 = self.up(x1)
        # input is CHW
        diffY = torch.tensor([x2.size()[2] - x1.size()[2]])
        diffX = torch.tensor([x2.size()[3] - x1.size()[3]])

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        if self.t:
            scale_shift  = self.block_time_mlp(t_emb)
            scale_shift  = scale_shift[:, None, :, None, None].expand(-1, num_actives, -1,x.shape[2],x.shape[3])
            scale_shift = scale_shift.flatten(0,1)
            
            scale, shift = scale_shift .chunk(2, dim=1)
            out = self.conv(x)
            
            
            #print("te",scale.shape, shift.shape, x.shape)
            out = out * (scale + 1) + shift
            #print("x",x.shape)
        return out



class UNet(nn.Module):
    def __init__(self,input_dim):
        super().__init__()
        self.red_conv =  nn.Conv2d(input_dim, 512, kernel_size=1)
        self.inc = nn.Sequential(Conv(3,32))
        
        self.down1 = nn.Sequential(Conv(32,64),Conv(64,64),nn.MaxPool2d(2))
        self.down2 = nn.Sequential(Conv(64,128),Conv(128,128),nn.MaxPool2d(2))
        self.down3 = nn.Sequential(Conv(128,256),Conv(256,256),)
        self.down4 = nn.Sequential(Conv(256,256),Conv(256,256),)

        self.up1 = Up(768,128)
        self.up2 = Up(256,64)
        self.up3 = Up(128,32)
        self.up4 = Up(64,32)

        self.out_conv = nn.Conv2d(32, 3, kernel_size=1)
        

    def forward(self,xt, per_inputs, num_actives,t_emb):
        x1 = self.inc(xt)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        per_features = self.red_conv(per_inputs)
        
        
        #$print("per_features", per_features.shape)
        #print("x5", x5.shape)
        #print("x4", x4.shape)
        #print("x3", x3.shape)
        #print("x2", x2.shape)
        #print("x1", x1.shape)
        
        x  = self.up1(x5,per_features, t_emb, num_actives)
        #print("up1",x.shape)
        
        x  = self.up2(x,x3, t_emb, num_actives)
        x  = self.up3(x,x2, t_emb, num_actives)
        x  = self.up4(x,x1, t_emb, num_actives)
        
        out = self.out_conv(x)
        #print("out", out.shape)
        
        return out
    
        
class DIFFEpsilon_predictor(nn.Module):
    

    def q_sample(self, x_start, t, noise=None, ):
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def predict_noise_from_start(self, x_t, t, x0):
        #print(extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape).shape, x_t.shape, x0.shape, t.shape)
        return (
                (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) /
                extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )
        
    def __init__(self, roi_align):
        super().__init__()

        self.roi_align = roi_align

        self.mse = nn.MSELoss(reduction='sum')
        
        timesteps = 1000
        betas = cosine_beta_schedule(timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others

        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))
        
        self.num_timesteps = timesteps

        self.diff_unet = UNet(384)
        self.bg_diff_unet = UNet(256)

        self.time_mlp =  nn.Sequential(
                    SinusoidalPositionEmbeddings(256),
                    nn.Linear(256,1024),
                    nn.GELU(),
                    nn.Linear(1024, 1024),
                    #nn.SiLU(), nn.Linear(512 * 4, 1024)
                )

        self.c_merge = nn.Sequential(
                nn.Conv2d(384 * 2, 384, kernel_size=1, stride=1, padding=0),nn.BatchNorm2d(384),nn.ReLU(),
                nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(384),nn.ReLU(),
                )
        self.c_erf = nn.Sequential(
                nn.Conv2d(1024, 384, kernel_size=1, stride=1, padding=0),nn.BatchNorm2d(384),nn.ReLU(),
                nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(384),nn.ReLU(),
                nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(384),nn.ReLU(),
                )
    


    def get_erf_rois(self, rois, expand_rate, num_active_classes, patch_tokens):
        large_rois = rois.clone()
        large_rois[:,1:]  =  large_rois[:,1:] * expand_rate
        large_roi_features = self.roi_align(patch_tokens, large_rois)
        large_roi_features = self.c_erf(large_roi_features)
        N, D, S, _ = large_roi_features.shape
        large_roi_features = large_roi_features.unsqueeze(1).expand(-1,num_active_classes,-1,-1,-1).reshape(N * num_active_classes, D, S, S)
        return large_roi_features
        
    def forward(self, x0, per_features, num_actives, bg_per_features, rois, patch_tokens):
        #t = torch.randint(0, self.num_timesteps, (1,), device=x0.device).long()
        timestep = torch.randint(0, self.num_timesteps, (rois.shape[0],), device=x0.device).long()
        
        t_emb = self.time_mlp(timestep)
        
        expand_rate = 2 - timestep /  self.num_timesteps
        expand_rate = expand_rate[:,None].expand(-1,4)
        erf_roi_features = self.get_erf_rois(rois, expand_rate, num_actives, patch_tokens)
        
        #print("erf", erf_roi_features.shape, t_emb.shape)
        
        feature_inputs = torch.cat([erf_roi_features, per_features], 1)
        per_features = per_features + self.c_merge(feature_inputs)
        
        #print("x0", x0.shape)
        b, c, s,s  = x0.shape
        
        x0 = x0.unsqueeze(1).expand(-1,num_actives+1, -1, -1, -1)
        
        noise = torch.randn_like(x0,  device=x0.device)
        
        xt = self.q_sample(x0, timestep, noise).float()
        
        #noise_obj = xt[:,:num_actives].flatten(0, 1)
        #noise_bg = xt[:,num_actives:].flatten(0, 1)
        
        xt_obj = xt[:,:num_actives]
        xt_obj = xt_obj.flatten(0, 1)
        
        xt_bg = xt[:,num_actives:]
        xt_bg = xt_bg.flatten(0, 1)

        #print("xt",xt_obj.shape,xt_bg.shape, noise_obj.shape, noise_bg.shape,)
        
        out_obj = self.diff_unet(xt_obj, per_features, num_actives, t_emb)
        out_bg = self.bg_diff_unet(xt_bg, bg_per_features, 1, t_emb)

        out = torch.cat([out_obj, out_bg],0)
        
        out = out.reshape(b,num_actives+1, c,s,s)
        pred_noise = self.predict_noise_from_start(noise, timestep, out)
        EL2 = torch.norm(pred_noise - noise, p=2, dim=[-1,-2,-3])
        return 1/EL2
        


