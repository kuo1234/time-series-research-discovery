import torch
from b_run import sinkhorn_cost


def test_temperature_is_pair_local():
    D = torch.linspace(.01,.69,225).reshape(1,15,15)
    batch = torch.cat([D, torch.full_like(D,.9), D*.01, D*5])
    for i in range(len(batch)):
        torch.testing.assert_close(sinkhorn_cost(batch[i:i+1])[0], sinkhorn_cost(batch)[i], atol=0, rtol=0)


if __name__ == '__main__':
    test_temperature_is_pair_local()
    print('CPU sinkhorn batch invariance passed')
