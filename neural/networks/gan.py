import math  # for pi

import torch  # the library that does the math
from torch import nn  # ready-made network layers

torch.manual_seed(0)  # same random numbers on every run


def real_dots(n):  # the real data: dots on a ring
    angle = torch.rand(n) * 2 * math.pi  # a random direction for each dot
    ring = torch.stack([angle.cos(), angle.sin()], dim=1)  # a point on the circle
    return ring + torch.randn(n, 2) * 0.05  # shake each dot a little


# The generator is the forger: random noise in, a fake dot out.
generator = nn.Sequential(  # run these layers in order
    nn.Linear(2, 16),  # 2 random numbers into 16 neurons
    nn.Tanh(),  # bend the results
    nn.Linear(16, 16),  # a second layer, for more complicated shapes
    nn.Tanh(),  # bend again
    nn.Linear(16, 2),  # out come the x and y of a fake dot
)  # end of the generator

# The discriminator is the detective: a dot in, a verdict out.
discriminator = nn.Sequential(  # run these layers in order
    nn.Linear(2, 16),  # the x and y of a dot into 16 neurons
    nn.LeakyReLU(0.2),  # keep positive values, shrink negative ones
    nn.Linear(16, 16),  # a second layer, for more complicated borders
    nn.LeakyReLU(0.2),  # the same again
    nn.Linear(16, 1),  # one score: above 0 means "real", below 0 means "fake"
)  # end of the discriminator

# The training: a contest between the two.
loss_fn = nn.BCEWithLogitsLoss()  # turns a score into a chance and checks the verdict
g_opt = torch.optim.Adam(generator.parameters(), lr=0.001, betas=(0.5, 0.9))  # trains the forger
d_opt = torch.optim.Adam(discriminator.parameters(), lr=0.002, betas=(0.5, 0.9))  # trains the detective
real, fake = torch.ones(256, 1), torch.zeros(256, 1)  # the two possible answers
g_losses, d_losses, snapshots = [], [], []  # a diary of the training for the web page

for step in range(4001):  # 4,001 rounds of the contest
    fakes = generator(torch.randn(256, 2))  # the forger makes 256 dots from noise

    # The detective's turn
    d_loss = loss_fn(discriminator(real_dots(256)), real)  # real dots should be called real
    d_loss = d_loss + loss_fn(discriminator(fakes.detach()), fake)  # fake dots should be called fake
    d_opt.zero_grad()  # forget the previous nudges
    d_loss.backward()  # work out the detective's mistakes
    d_opt.step()  # the detective gets a little sharper

    # The forger's turn
    g_loss = loss_fn(discriminator(fakes), real)  # the forger wants its fakes called real
    g_opt.zero_grad()  # forget the previous nudges
    g_loss.backward()  # learn from the detective what gave the fakes away
    g_opt.step()  # the forger gets a little better

    if step % 200 == 0:  # every 200 rounds
        g_losses.append(g_loss.item())  # write the forger's loss in the diary
        d_losses.append(d_loss.item())  # and the detective's loss
        both = [*generator.parameters(), *discriminator.parameters()]  # the weights of both
        snapshots.append([p.detach().clone() for p in both])  # keep a copy of them

distance = generator(torch.randn(2000, 2)).norm(dim=1)  # how far fakes are from the center
print(f"Fakes sit {distance.mean():.2f} ± {distance.std():.2f} from the center (real: 1.00 ± 0.05)")  # result
