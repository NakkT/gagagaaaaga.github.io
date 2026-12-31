import torch  # the library that does the math
from torch import nn  # ready-made network layers

torch.manual_seed(1)  # same random numbers on every run

# The data: 400 dots. A dot belongs to group 1 if it is inside a circle.
points = torch.rand(400, 2) * 2 - 1  # random x and y between -1 and 1
inside = points.pow(2).sum(dim=1) < 0.45  # is x² + y² small enough to be inside?
labels = inside.float().unsqueeze(1)  # turn True/False into 1/0, one per row

# The network: numbers only ever move forward, from layer to layer.
model = nn.Sequential(  # run these layers in order
    nn.Linear(2, 5),  # 2 inputs into 5 neurons: multiply by weights, add up
    nn.Tanh(),  # bend each sum into the range -1 to 1
    nn.Linear(5, 4),  # those 5 results into 4 more neurons
    nn.Tanh(),  # bend again, so layers can build curves
    nn.Linear(4, 1),  # 4 results into 1 score
    nn.Sigmoid(),  # squash the score into a chance from 0 to 1
)  # end of the network

# The training: guess, measure the mistake, nudge every weight, repeat.
loss_fn = nn.BCELoss()  # big when a confident guess is wrong
optimizer = torch.optim.Adam(model.parameters(), lr=0.03)  # decides the size of each nudge
losses, snapshots = [], []  # a diary of the training for the web page

for step in range(401):  # go over all the dots 401 times
    guess = model(points)  # forward pass: a chance for every dot
    loss = loss_fn(guess, labels)  # how wrong were the guesses?
    losses.append(loss.item())  # write the loss in the diary
    snapshots.append([p.detach().clone() for p in model.parameters()])  # and the weights
    optimizer.zero_grad()  # forget the previous nudges
    loss.backward()  # work out how each weight caused the mistake
    optimizer.step()  # nudge every weight to be a little less wrong

correct = ((guess > 0.5) == inside.unsqueeze(1)).float().mean().item()  # share of right answers
print(f"Loss {losses[0]:.3f} to {losses[-1]:.3f}, {correct:.1%} of dots right")  # show the result
