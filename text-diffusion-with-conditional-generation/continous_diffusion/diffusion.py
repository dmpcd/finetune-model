import torch
from torch import Tensor
from torch.distributions.categorical import Categorical

from composer.models import ComposerModel

from tqdm import tqdm
import math
import random


from .model import DiffusionTransformer
from .loss import Loss
from .model import DiffusionTransformer
from .utils import bmult
from .embedding import Embedder
from .masking import MaskMaker
from .scheduling import AdaptiveSchedule


class Diffusion(ComposerModel):
    def __init__(self, model:DiffusionTransformer, embedder:Embedder, Loss:Loss, mask_maker:MaskMaker, p_self_cond=0.2, p_mask_cond=0.0):

        super().__init__()

        self.model=model

        self.Loss=Loss
        self.embedder= embedder
        self.noise_schedule=Loss.noise_schedule
        self.tokenizer=self.embedder.tokenizer
        self.mask_maker = mask_maker

        self.p_self_cond=p_self_cond
        self.p_mask_cond=p_mask_cond

        self.n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def make_sample(self,tokens):
        # Handle both dict and tensor inputs
        if isinstance(tokens, dict):
            tokens = tokens['input_ids']
        
        attn_mask=tokens!=self.embedder.pad_token

        t = self.noise_schedule.sample(shape=(tokens.shape[0],))
        sigma = t.to(tokens.device)
        #masking=self.mask_maker(tokens.shape,tokens.device)
        masking = torch.ones(tokens.shape, dtype=torch.bool, device=tokens.device)


        x =  self.embedder(tokens) * math.sqrt(self.embedder.embed_dim)
        #noised_embeddings = masking.unsqueeze(-1) *(x.clone() + bmult(torch.randn_like(x), sigma))
        noised_embeddings = x.clone() + bmult(torch.randn_like(x), sigma)
        #clean_embeddings = ~masking.unsqueeze(-1) * x.clone()
        clean_embeddings = torch.zeros_like(x)

        self_cond=random.random() < self.p_self_cond
        #if random.random()<self.p_mask_cond:
           # clean_embeddings = torch.zeros_like(clean_embeddings)

        return noised_embeddings, clean_embeddings, sigma, attn_mask, masking, self_cond

    def specialized_forward(self,noised_embeddings,clean_embeddings,sigma,attn_mask=None,masking:Tensor=None,self_cond=False): #think of a better name for this funciton
        m = torch.ones_like(noised_embeddings) if masking is None else masking.float().unsqueeze(-1).expand(noised_embeddings.shape)

        #self_cond is either a bool (usually used for training) or a tensor of the pre-computed self-conditioning
        if isinstance(self_cond,bool):
            self_cond=torch.zeros_like(noised_embeddings)

        if self_cond is True:
            with torch.no_grad():
                x=self.model(noised_embeddings,clean_embeddings,self_cond,m,sigma,attn_mask,masking)
                self_cond=self.embedder.expected_embedding(x)
        
        return self.model(noised_embeddings,clean_embeddings,self_cond,m,sigma,attn_mask,masking)

    def forward(self,batch):
        # Extract input_ids from the batch dictionary if needed
        if isinstance(batch, dict):
            tokens = batch['input_ids']
        else:
            tokens = batch
            
        noised_embeddings, clean_embeddings, sigma, attn_mask, masking, self_cond= self.make_sample(tokens)
        out=self.specialized_forward(noised_embeddings,clean_embeddings,sigma,attn_mask,masking,self_cond)
        return out,sigma,attn_mask,masking

    def loss(self,outputs,batch):
        output_embeddings,sigma,attn_mask,masking=outputs
        masking=torch.logical_and(attn_mask,masking)
        
        # Extract input_ids from the batch dictionary if needed
        if isinstance(batch, dict):
            tokens = batch['input_ids']
        else:
            tokens = batch
            
        return self.Loss(tokens,output_embeddings,sigma,masking) 

    @torch.no_grad()
    def infill(self,tokens,n_steps):
        masking=tokens==self.embedder.mask_token
        # attn_mask=tokens!=self.embedder.pad_token # not 100% sure what to do with it
        device=next(self.parameters()).device

        x = self.embedder(tokens) * math.sqrt(self.embedder.embed_dim)
        noised_embeddings = masking.unsqueeze(-1) *(torch.randn(x.shape, device=device) * self.noise_schedule.tmax)
        clean_embeddings = ~masking.unsqueeze(-1) * x
        
        return self.denoise(noised_embeddings,clean_embeddings,self.noise_schedule.tmax,n_steps,masking)

    @torch.no_grad() 
    def prefix_masked_generate(self, prompt_tokens, continuation_length, num_steps=50):
        """Generate continuation while preserving prompt embeddings during diffusion"""

        device = next(self.parameters()).device
        batch_size = prompt_tokens.shape[0]
        prompt_length = prompt_tokens.shape[1]
        total_length = prompt_length + continuation_length
        
        print(f"🔧 Debug: prompt_length={prompt_length}, continuation_length={continuation_length}, total_length={total_length}")
        
        # Get clean prompt embeddings (preserved throughout)
        prompt_embeddings = self.embedder(prompt_tokens) * math.sqrt(self.embedder.embed_dim)
        print(f"🔧 Debug: prompt_embeddings shape = {prompt_embeddings.shape}")
        
        # Initialize continuation with noise  
        continuation_embeddings = torch.randn(
            batch_size, continuation_length, self.embedder.embed_dim,
            device=device
        ) * self.noise_schedule.tmax
        print(f"🔧 Debug: continuation_embeddings shape = {continuation_embeddings.shape}")
        
        # Combine prompt + continuation
        x = torch.cat([prompt_embeddings, continuation_embeddings], dim=1)
        print(f"🔧 Debug: combined x shape = {x.shape}")
        
        # Create masking for the continuation part only
        masking = torch.zeros(batch_size, total_length, dtype=torch.bool, device=device)
        masking[:, prompt_length:] = True  # Only mask continuation tokens
        
        # Build timesteps as in standard denoise()
        timesteps = self.noise_schedule.make_timesteps(num_steps, device=device).unsqueeze(1)

        # Initialize combined embeddings (prompt + noisy continuation)
        x = torch.cat([prompt_embeddings, continuation_embeddings], dim=1)

        # Prepare masks once
        m = masking.float().unsqueeze(-1).expand(x.shape)

        # Initialize self-conditioning buffer
        x_i = torch.zeros_like(x)

        # Diffusion loop (operate in embedding space)
        for i in range(num_steps - 1):
            # Split into noised and clean parts
            noised_embeddings = masking.unsqueeze(-1) * x
            clean_embeddings = (~masking).unsqueeze(-1) * x

            # Predict logits with specialized_forward, then map to embeddings
            logits = self.specialized_forward(
                noised_embeddings=noised_embeddings,
                clean_embeddings=clean_embeddings,
                sigma=timesteps[i],
                attn_mask=None,
                masking=masking,
                self_cond=x_i
            )
            x_i = self.embedder.expected_embedding(logits)

            # Euler update on embeddings for the masked continuation only
            derivative = (noised_embeddings - x_i) / timesteps[i]
            delta_t = timesteps[i + 1] - timesteps[i]
            updated_noised = noised_embeddings + derivative * delta_t

            # Merge back: keep prompt embeddings fixed, update continuation embeddings
            x = torch.where(
                masking.unsqueeze(-1),
                updated_noised,
                clean_embeddings
            )

        # Final logits at the last step (return logits for sampling)
        noised_embeddings = masking.unsqueeze(-1) * x
        clean_embeddings = (~masking).unsqueeze(-1) * x
        final_logits = self.specialized_forward(
            noised_embeddings=noised_embeddings,
            clean_embeddings=clean_embeddings,
            sigma=timesteps[-1],
            attn_mask=None,
            masking=masking,
            self_cond=x_i
        )

        print(f"🔧 Debug: final prediction shape = {final_logits.shape}")

        return final_logits
    
    @torch.no_grad()
    def generate(self, batch_size, sequence_lenght, n_steps):
        """
        It denoises the embedded input x for n_steps starting from t_max to t_min
        """
        shape=(batch_size,sequence_lenght,self.embedder.embed_dim) 
        device=next(self.parameters()).device

        noised_embeddings = torch.randn(shape, device=device) * self.noise_schedule.tmax
        clean_embeddings = torch.zeros(shape,device=device)
        
        return self.denoise(noised_embeddings,clean_embeddings,self.noise_schedule.tmax,n_steps)
    
    @torch.no_grad()
    def denoise(self, noised_embeddings, clean_embeddings, noise_level, n_steps, guidance=1., masking=None):
        device=next(self.parameters()).device
        timesteps=self.noise_schedule.make_timesteps(n_steps,tmax=noise_level,device=device).unsqueeze(1)
        x_i=torch.zeros_like(noised_embeddings) 

        for i in tqdm(range(n_steps-1)):        
            logits=self.specialized_forward(noised_embeddings,clean_embeddings,timesteps[i],masking,self_cond=x_i)
            cond_logits=self.specialized_forward(noised_embeddings,torch.zeros_like(noised_embeddings),timesteps[i],masking,self_cond=x_i)

            # x_i will be used as self-conditioning in the next step
            x_i = guidance*self.embedder.expected_embedding(logits) + (1-guidance)*self.embedder.expected_embedding(cond_logits)

            derivative=(noised_embeddings-x_i)/timesteps[i]
            
            delta_t=timesteps[i+1]-timesteps[i]
            noised_embeddings = noised_embeddings + derivative * delta_t   # x_{t+1} = x_t + (dx/dt) * Δt
        
        return self.specialized_forward(noised_embeddings,clean_embeddings,timesteps[-1],self_cond=x_i) 

    
    def generate_text(self,batch_size,text_lenght,n_steps=2000,file=None):
        logits=self.generate(batch_size,text_lenght,n_steps)

        distrubution=Categorical(logits=logits)
        sample=distrubution.sample()

        generated_text=self.tokenizer.batch_decode(sample)
        if file is None:
            print(generated_text)
            return

        with open(file,'w') as file:
            file.write("\n".join(generated_text))





class DiffusionModel(Diffusion):
    def __init__(self,embed_dim,hidden_dim,qkv_dim,num_heads,cond_dim,n_blocks,tokenizer,p_self_cond=0.0):
        num_embeddings=tokenizer.vocab_size
        dit=DiffusionTransformer(embed_dim,num_embeddings,hidden_dim,qkv_dim,num_heads,cond_dim,n_blocks)
        embedder=Embedder(tokenizer,embed_dim)
        schedule=AdaptiveSchedule(tmin=0.01,tmax=200, mu=3., sigma=2., height=6., offset=-1.)
        loss=Loss(schedule)
        
        from .masking import NoMaskMaker
        mask_maker=NoMaskMaker()
        super().__init__(dit, embedder, loss, mask_maker, p_self_cond, p_mask_cond=0.0)