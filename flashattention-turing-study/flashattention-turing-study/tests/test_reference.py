import unittest
import torch
from attention_study.attention import inputs, reference, tiled_attention

class ReferenceTests(unittest.TestCase):
    def test_output_and_gradients(self):
        for n in (7,13):
            for hk in (4,2,1):
                for causal in (False,True):
                    with self.subTest(n=n,hk=hk,causal=causal):
                        base=inputs(1,n,4,8,hk,device='cpu',dtype=torch.float64)
                        a=tuple(x.clone().requires_grad_() for x in base)
                        b=tuple(x.clone().requires_grad_() for x in base)
                        r=reference(*a,causal=causal)
                        t=tiled_attention(*b,causal=causal,block_m=4,block_n=3)
                        torch.testing.assert_close(t,r,atol=1e-10,rtol=1e-10)
                        g=torch.ones_like(r)
                        for x,y in zip(torch.autograd.grad(r,a,g),torch.autograd.grad(t,b,g)):
                            torch.testing.assert_close(x,y,atol=1e-10,rtol=1e-10)

if __name__=='__main__': unittest.main()
