"""Synthetic checks only. Run with python -I test_context.py."""

import importlib.util
from pathlib import Path

import torch


# Isolated mode omits the script directory from sys.path.
spec = importlib.util.spec_from_file_location('ctx02_context', Path(__file__).with_name('context.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def checked(x, columns):
    result = module.scores(x, columns)
    assert set(result) == {'CTX', 'ALT', 'NULL'}
    for y in result.values():
        assert y.shape == columns.shape and y.device == x.device
        assert y.dtype == torch.float32 and torch.isfinite(y).all()
        assert (y >= 0).all()
    return result


def run(device):
    cols = torch.arange(24, device=device) % 15
    x = torch.full((24, 225, 896), 3.75, device=device)
    for y in checked(x, cols).values():
        assert (y == 0).all()

    edges = torch.tensor([0, 14], device=device)
    grid = x[:2].view(2, 15, 15, 896).zero_()
    grid[0, :, 0] = 2
    grid[1, :, 14] = 2
    for y in checked(x[:2], edges).values():
        torch.testing.assert_close(y, torch.full_like(y, 2.0))

    # At the left edge, column 6 repeats the target and all three visible
    # right offsets; attention should predict better than uniform averaging.
    grid.zero_()
    for col in (0, 6):
        grid[0, :, col, 0] = 1
        for offset in (2, 3, 4):
            grid[0, :, col + offset, offset] = 1
    grid[1] = grid[0].flip(1)
    pattern = checked(x[:2], edges)
    for y in pattern.values():
        torch.testing.assert_close(y[0], y[1])
    for key in ('CTX', 'ALT'):
        assert (pattern[key] < pattern['NULL']).all()

    x.normal_()
    original = checked(x, cols)
    order = torch.randperm(len(cols), device=device)
    shuffled = checked(x[order], cols[order])
    single = checked(x[7:8], cols[7:8])
    for key, y in original.items():
        torch.testing.assert_close(shuffled[key], y[order])
        torch.testing.assert_close(single[key], y[7:8])

    # Changing either immediate neighbor must not change a fixed-token score.
    band = (torch.arange(15, device=device) - cols[:, None]).abs() == 1
    x.view(24, 15, 15, 896).masked_fill_(band[:, None, :, None], 999.0)
    guarded = checked(x, cols)
    for key, y in original.items():
        torch.testing.assert_close(guarded[key], y)

    x[0, 0, 0] = torch.nan
    x[1, 1, 0] = torch.inf
    x[2, 2, 0] = -torch.inf
    x[3, 3, 0] = torch.finfo(torch.float32).max
    checked(x, cols)
    print(f'ctx02 OK ({device})')


if __name__ == '__main__':
    torch.manual_seed(42)
    run('cpu')
    if torch.cuda.is_available():
        run('cuda')
