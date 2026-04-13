## Adapting Generative and Foundation Models for Palmprint Recognition

### Declaration: Late Days

We have availed 1 late day for this submission.

---

### Summary (Please Read)
Our GitHub submission adheres to the submission instructions, and it includes the following: 
- [Honor Code](#honor-code) in ```readme.txt``` file.
- [Instructions](#instructions) in this ```README.md``` on how to run the code.
- Video presentation demo of the code: ```video_demo.mkv``` or on this [link](https://drive.google.com/drive/folders/1imFd6svjV7Ouux_j2uleY-fmcmnvnZ1O?usp=sharing) for complete demo.
- Code (with comments) that we have written/modified in the repository. For clarity, this ```README.md``` file lists the [locations](#annotated-code-and-file-locations) of all such files containing our code, along with [annotations](#annotated-code-and-file-locations).
- ```./convincingDirectory/```
<!-- - ```ReflectionEssay.pdf``` -->
- ```ProjectReport.pdf```

---

### Honor Code

Please check ```readme.txt```

---

### Instructions

Please change directory to ```code``` first before reading the instructions below.

```
cd code/
```

#### Setting up the environment

We have used a conda environment for this project. The requirements file can be found in ```./convincingDirectory/requirements.txt``` and the dependencies can be installed. However, to save time and avoid depencency version issues, one can directly download our environment (called ```recognition```) from [here](https://drive.google.com/file/d/1ZTsXaVyi6UGTPRfxiFUzj8pMzNSSPH1C/view?usp=sharing), extract the ```recognition.tar.gz``` file directly in their ```miniconda/envs``` folder, and then activate the environment as:

```
conda activate recognition
```

#### Generating Synthetic Palmprints
To generate synthetic palmprints using the diffusion trained using our proposed ```timestep-dependent perceptual loss```, first change directory:

```
cd diffpalm/diffpalm/
```

Then, download the pretrained checkpoint from [here](https://drive.google.com/drive/folders/1cdTRzUQiXazru3E3zAEKIXDbRqnJnDe3), and place in under ```./final_checkpoints/diffusion-netpalm-scale-128-perceptual/```, and run the following script:

```

./final_sample.sh
```
The outputs will be stored in ```./final_outputs/test-perceptual/results```. and will look something like this: <br> 

![Samples](./convincingDirectory/samples.png)

In the ```final_sample.sh``` bash script, if you want the number of IDs, it can be done using the ```NUM``` flag, and to change number of samples per ID, change the ```SAME_NUM``` flag. Make sure the ```SAMPLES``` flag (total number of samples) is always equal to ```NUM * SAME_NUM```. <br>

For training the diffusion model, the following script can be used, first download the training dataset from [here](https://drive.google.com/drive/folders/1IOf4iMo9fsmvzS9dvFKmxAkWZ4YW-pCU?usp=sharing), then set the dataset path to the ```DATA_DIR``` flag in the ```final_train.sh``` script, and run:

```
./final_train.sh
```

Make sure the ```--use_image_recon_loss``` flag is set to ```True``` in the script, so that the model is trained using our proposed ```timestep-dependent perceptual loss```. The training log with look something like this:

```python
grad_norm,loss,loss_q0,loss_q1,loss_q2,loss_q3,mse,mse_q0,mse_q1,mse_q2,mse_q3,param_norm,perceptual,perceptual_q0,perceptual_q1,perceptual_q2,perceptual_q3,samples,step,vb,vb_q0,vb_q1,vb_q2,vb_q3 
0.022709521097570035,0.005863240920007229,0.017231047824572986,0.0030100027465128467,0.0015963254968243603,0.0007035285886688922,0.0035336583387106657,0.012179253941319666,0.000980055379581505,0.00024645583088338187,5.023994685871002e-05,381.150077069328,0.0015692331362515688,0.0021983231867232127,0.002022648051414373,0.001347627507608482,0.0006526740747046589,128,0,0.0007603499107062817,0.002853470841380518,7.2993274622084375e-06,2.2421658193731046e-06,6.145670755154849e-07

...
```
```
----------------------------
| grad_norm     | 0.0227   |
| loss          | 0.00586  |
| loss_q0       | 0.0172   |
| loss_q1       | 0.00301  |
| loss_q2       | 0.0016   |
| loss_q3       | 0.000704 |
| mse           | 0.00353  |
| mse_q0        | 0.0122   |
| mse_q1        | 0.00098  |
| mse_q2        | 0.000246 |
| mse_q3        | 5.02e-05 |
| param_norm    | 381      |
| perceptual    | 0.00157  |
| perceptual_q0 | 0.0022   |
| perceptual_q1 | 0.00202  |
| perceptual_q2 | 0.00135  |
| perceptual_q3 | 0.000653 |
| samples       | 128      |
| step          | 0        |
| vb            | 0.00076  |
| vb_q0         | 0.00285  |
| vb_q1         | 7.3e-06  |
| vb_q2         | 2.24e-06 |
| vb_q3         | 6.15e-07 |
----------------------------
```

Notice the perceptual loss is being logged under the tag ```perceptual```, meaning the diffusion model is being training with the proposed loss.

#### Train/Test the Recognition Model with Diffusion Feature Mapping Module (DFMM)

To train recognition model using our proposed ```Diffusion Feature Mapping Module (DFMM)```, first change the directory to:

```
./code/recognition/arcface_torch/
```

Then, download the training dataset (```tongji_112x112```) from [here](https://drive.google.com/drive/folders/1LSM4D-7zquS7gv7Eco2098Q_NhUEm9Bl?usp=sharing), extract the ```tar.gz``` file and change the dataset path in the ```./configs/02_mapper_real.py``` file:

```
config.rec = "<path to dataset>"
```

Now, simply run the training script:

```
./final_train_recog.sh
```

This runs the ```train_v3.py``` file which integrates the diffusion mapper implemented in ```diffpalm/diffusion/diffusion_mapper.py``` with the recongition model's training pipeline.

The training log will look something like this:

```python
Training: 2026-04-12 01:48:27,895-Speed 117.15 samples/sec   Loss 42.6450   LearningRate 0.009947   Epoch: 0   Global Step: 20   Fp16 Grad Scale: 16384   Required: 3 hours
```

For evaluation, download the [recognition model](https://drive.google.com/file/d/1wwy514xurf7dRow_RdLkEvrbM-Jz5Myf/view?usp=sharing) checkpoint trained using our proposed DFMM, and place it under ```./final_checkpoint/02_mapper_real/```. Download a test dataset from [here](https://drive.google.com/drive/folders/1ZNqjeEenF1WXXlS9VXnVJoBIv1M5yN7G?usp=sharing), and update the path under the ```DATASET_ROOT``` in the ```./final_eval.sh``` script, then run it as:

```
./train_eval.sh
```
This will evaluate the model and report the model accuracy and true match rates (TMR@FMR) like this:

```python
Dataset:  iitd
Pairs: 106106 (genuine=6106, impostor=100000)
TAR @ FAR=1.00e-01: 74.46774%  (std=0.00000)
Accuracy: 96.98603% (std=0.00000%)
```

---

### Annotated Code and File Locations

#### Time-Step Dependent Perceptual Loss
- The code implementation can be found in ```./diffpalm/diffusion/guided_diffusion/guided_diffusion.py``` (Lines: 969- 993), and a VGG feature extraction module with lazy loading from cache (Lines: 866 - 897). The model checkpoint can be found [here](https://drive.google.com/drive/folders/1cdTRzUQiXazru3E3zAEKIXDbRqnJnDe3?usp=sharing).

A code snippet for the proposed loss function is as follows:

```python
class GuidedDiffusion(nn.Module):
    ...
    def training_losses(self, model, x_start, t, model_kwargs=None, noise=None):
        ...
        # recover image at time-step t from the model's estimated noise
        alpha_t_bar = _extract_into_tensor(self.alphas_cumprod, t, x_t.shape)
        recover_img_t = (x_t - th.sqrt(1 - alpha_t_bar) * model_output)/th.sqrt((alpha_t_bar))
        recover_img_t = recover_img_t.clamp(-1, 1)

        # extract VGG features from original and reconstructed images
        feature_x_start = self.extract_vgg_features(x_start).detach()
        feature_recover_img_t = self.extract_vgg_features(recover_img_t)
            
        lambda_t = t.float()/self.num_timesteps # decides the weightage of image_reconstuction_loss

        # compute loss
        terms["perceptual"] = (1 - lambda_t) * mean_flat((feature_x_start - feature_recover_img_t) ** 2)
        terms["loss"] = terms["loss"] + terms["perceptual"]
        ...
...

```
- The VGG extraction module is implemented with lazy loading from cache, which means that the VGG model is only loaded when the perceptual loss is computed for the first time, and then it is stored in a cache for subsequent use. This helps to save memory and computational resources when the perceptual loss is not needed for every training step.

```python
class GuidedDiffusion(nn.Module):
    ...
    def _load_vgg(self, device):
        # lazy loading: don't load vgg model again if already in cache
        if not hasattr(self, "_vgg_model"):
            print('loading vgg model...')
            from torchvision.models import vgg16, VGG16_Weights
            vgg = vgg16(weights=VGG16_Weights.DEFAULT)
            
            vgg.eval()
            for p in vgg.parameters():
                p.requires_grad_(False)

            self._vgg_model = vgg

        # load from cache
        vgg = self._vgg_model.to(device=device)

        return vgg

    def extract_vgg_features(self, x):
        
        # mean and std required to normalize the input image for vgg
        mean = (th.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)).to(x.device)
        std = (th.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)).to(x.device)

        # rescale and normalize 
        vgg = self._load_vgg(device=x.device)
        x = (x + 1)/2 # convert to [0, 1]
        x = (x - mean)/std # normalize for vgg

        # get features
        out = vgg.features[:16](x)
        out = F.normalize(out, dim=1)
        
        return out
    ...
```

#### Diffusion Feature Mapping Module (DFMM)

This is implemented in ```./diffpalm/diffusion/guided_diffusion/diffusion_mapper.py```. It is lightweight feature mapper that projects diffusion multi-timestep feature embeddings extracted from a pre-trained diffusion model U-Net to the recognition model's embedding space.

```python
class DiffusionFeatureMapper(nn.Module):
    def __init__(self, in_channels=512, hidden_channels=64, out_channels=3, dim=512):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        
        self.conv2 = nn.Conv2d(hidden_channels, 2* hidden_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(2 * hidden_channels)
        
        self.conv3 = nn.Conv2d(2 * hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(hidden_channels)
        
        self.conv_1x1 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, padding=0)
        
        self.fc = nn.Linear(hidden_channels, dim)
        
    def forward(self, x):

        # input x with comprise of features extracted from the middle layers of the pretrained U-Net model

        x = F.relu(self.bn1(self.conv1(x))) # map input channels using convolution layers to B x 64 x H x W
        x = F.relu(self.bn2(self.conv2(x))) # double the features channels to B x 128 x H x W (padding=1)
        x = F.relu(self.bn3(self.conv3(x))) # squeeze the channels again to B x 64 x H x W
        out = F.relu(self.conv_1x1(x)) # a 1x1 convolution for channel mixing: B × 64 × H × W
        
        out = F.adaptive_avg_pool2d(out, (1, 1)) # aggregate spatial information by averaging each channel: B × 64 × 1 × 1
        out = out.view(out.size(0), -1) # flattening: B × 64
        
        out = self.fc(out) # increase dimensions to B x 512 to match the recognition model embedding dimensions

        return out
```

The figure below depicts our design of this module in four steps: (a) Noise prediction (b) Multi-Timestep Feature Extraction, (c) Diffusion Feature Mapping Module (d) Embedding Fusion with a Recognition Model. We have implemented steps (a)-(c), are working on to integrate this module with the recognition model training pipeline (step (d)), after which we can compile the results. 

![Diffusion Mapper](./convincingDirectory/diffusion_mapper.jpg)

#### Integrating DFMM with Recognition Pipeline

This is implemented in ```./recognition/arcface_torch/train_v3.py``` which intergrates the diffusion mapper (implemented in the previous step) to the recognition model pipeline. This file is essentially a modified version of ```./recognition/arcface_torch/train_v3.py```.

- Link and import required functions from diffusion

```python
# add path to diffpalm repo
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "diffpalm", "diffusion"))

# import from diffusion
import torch.nn.functional as F

from guided_diffusion.diffusion_mapper import (
    DiffusionFeatureMapper, 
    create_argparser,
    palm_model_and_diffusion_defaults)

from guided_diffusion.script_util import (
    sr_create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)
```

- Load the pretrained diffusion model (set ```requires_grad=False```), Lines: 79-92.

```python
...
# diffusion args
    diff_args, _ = create_argparser().parse_known_args()
    diff_model, diffusion = sr_create_model_and_diffusion(
        **args_to_dict(diff_args, palm_model_and_diffusion_defaults().keys())
    )

    state = torch.load(diff_args.model_path, map_location="cpu")
    diff_model.load_state_dict(state)

    if diff_args.use_fp16:
        diff_model.convert_to_fp16()
    
    # return middle-layer features from diffusion model
    diff_model.cuda().eval()
    diff_model.return_features = True

    for p in diff_model.parameters():
        p.requires_grad_(False)
...
```

- Determine the number of channels in the middle layer of the U-Net using dummy input to the diffusion model (this information is required by the ```DiffusioFeatureMapper```) (Lines 94-100):

```python
# determine in_channels (U-Net middle layer)
    with torch.no_grad():
        img_test = torch.randn(1, 3, 128, 128, device="cuda")
        low_res_test = torch.randn(1, 1, 128, 128, device="cuda")
        t_test = torch.zeros(1, dtype=torch.long, device="cuda")
        _, middle_ft = diff_model(img_test, t_test, low_res=low_res_test)
        in_ch = middle_ft.shape[1]
```
- Initialize ```DiffusionFeatureMapper``` and register the module to the training parameters (Lines 145-148, and 192-197):

```python 
# initialize DiffusionFeatureMapper
    mapper = DiffusionFeatureMapper(in_channels=in_ch, dim=cfg.embedding_size).cuda()
    mapper.train()
...

params=[{"params": backbone.parameters()}, 
                    {"params": module_partial_fc.parameters()},
                    {"params": mapper.parameters()}
                    ]
...
```

- Extracting multi-timestep embeddings and fusing with the recognition model embeddings in the training loop (Lines 251-284):

```python
...
            with torch.no_grad():
                img_diff = F.interpolate(img, size=(128, 128), mode='bicubic', align_corners=False)
                
                ...

                t_step_list = [1, 250, 500, 750]
                features_t = []
                noise = torch.randn_like(img_diff)
                # extract features at time-steps
                for t_step in t_step_list:
                    t = torch.full((batch_dim, ), t_step, device=img_diff.device, dtype=torch.long)
                    # get x_t from img
                    x_t = diffusion.q_sample(img_diff, t, noise=noise)
                    # extract feature
                    _, middle_ft = diff_model(x_t, t, **diff_model_kwargs)
                    features_t.append(middle_ft)
            
            # map multi-timestep features to a common embedding space using DiffusionFeatureMapper
            embedding_t = [mapper(ft) for ft in features_t]
            # stack the multi-timestep embeddings
            embeddding_stack = torch.stack(embedding_t, dim=1)
            # combine embeddings via mean
            emb_diff = embeddding_stack.mean(dim=1)
            
            # fuse both arcface and diffusion feature embeddings
            sum_emb = (local_embeddings + emb_diff).float()
            emb_final = F.normalize(sum_emb, dim=1).to(local_embeddings.dtype) # fix fp16 and fp32 clash

            loss: torch.Tensor = module_partial_fc(emb_final, local_labels)

...
```

#### Foundation Models
These are implemented and commented under ```./foundation_models/```.
The video demo to run code is available [here](https://drive.google.com/file/d/11vqULO9_fjTS0R0aGBNXJxEusvj73ZtA/view?usp=sharing).

#### Setting up the environment
Navigate to the ```./foundation_models/``` directory 
```
cd foundation_models
```

We have used a Python virutal environment for this project. The requirements file can be found in ```./convincingDirectory/requirements.txt``` and the dependencies can be installed. However, to save time and avoid depencency version issues, one can directly download our environment (called ```cs763_foundation.tar.gz```) from [here](https://drive.google.com/file/d/1brdCyqNd4nuUqz6kzRlMRPZ2Ci2ad3-u/view?usp=sharing), extract the ```cs763_foundation.tar.gz``` file directly in the ```/foundation_models``` folder, and then activate the environment as:

```
source cs763_foundation/Scripts/activate
```

For Classification, download the [embeddings](https://drive.google.com/drive/folders/1ea7jRrFyJI15TGVzkZ16Gc_m1psfTYtd?usp=sharing) and place them under ```/code/```, or a directory of your choice and update the corresponding classifier files.
The classification can be run using the following sh filein ```/foundations/```

```
./run_classification.sh
```
The embeddings can be generated by running the corresponding ```clip_model``` and ```dino_model``` files.
```
python clip_model.py
``` 

```
python dino_model.py
``` 

The fusion embeddings can be generated as follows (Assuming you are in ```foundation_models```)
```
cd ..
cd feature_combination
python combination_strategies.py
```

<!-- 
### Video Demo

### Project Report and Reflection Summary -->