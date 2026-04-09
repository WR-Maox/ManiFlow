from collections import defaultdict

import torch
from maniflow.model.diffusion.ditx_block import DiTXBlock, CrossAttention, AttnScore


D_attn_score = defaultdict(list)
def get_attnscore(name):
    def hook(module, inputs, outputs):
        D_attn_score[name].append(outputs[0].detach())
    return hook



if __name__ == '__main__':
    from maniflow.model.diffusion.ditx import DiTX

    """
    input_dim: int,
    output_dim: int,
    horizon: int,
    n_obs_steps: int = None,
    """
    
    model = DiTX(128, 128, 6, 2)

    for n,m in model.named_modules():
        if isinstance(m, CrossAttention):
            print(n, m)
            m.fused_attn = False
            m.attn_score.register_forward_hook(get_attnscore(n))

    """
    Forward pass of the DiTX model.
    Input:
        x: (B,T,input_dim)
        timestep: (B,) or int, maniflow time step t
        target_t: (B,) or float, the target absolute or relative time for the consistency flow training process
        vis_cond: (B,T, vis_cond_dim) 
        lang_cond: (B,) or list of strings, language condition input
        **kwargs: additional arguments
    output: 
        action: (B,T,output_dim)
    """

    f_step = 5
    for _ in range(f_step):
        f_x = torch.randn(1,6,128)
        f_timestep = 10
        f_target_t = 0.5
        vis_cond = torch.randn(1,49,256)
        lang_cond = ["example language condition"]

        o = model(f_x, f_timestep, f_target_t, vis_cond, lang_cond)

for k,v in D_attn_score.items():
    print(k, len(v), v[0].shape)
    print([(torch.min(_), torch.max(_)) for _ in v])
    