import torch  # the library that does the math
from sklearn.datasets import load_digits  # 1,797 small scans of handwritten digits
from torch import nn  # ready-made network layers

torch.manual_seed(3)  # same random numbers on every run

# The data: pictures only. The network is never told which digit it sees.
digits = load_digits()  # load the pictures
images = torch.tensor(digits.data).float() / 16  # each picture is a row of 64 numbers, 0 to 1
order = torch.randperm(len(images))  # shuffle the pictures
train, test = order[:1400], order[1400:]  # learn from 1,400 and keep 397 to check

# The encoder squeezes 64 numbers down to 2.
encoder = nn.Sequential(  # run these layers in order
    nn.Linear(64, 32),  # 64 pixels into 32 neurons
    nn.Tanh(),  # bend the results, so that curves are possible
    nn.Linear(32, 2),  # 32 into only 2 numbers: this is the code
)  # end of the encoder

# The decoder has to rebuild the whole picture from those 2 numbers.
decoder = nn.Sequential(  # run these layers in order
    nn.Linear(2, 32),  # the 2 numbers into 32 neurons
    nn.Tanh(),  # bend the results
    nn.Linear(32, 64),  # 32 back into 64 pixels
    nn.Sigmoid(),  # keep every pixel between 0 and 1
)  # end of the decoder

# The training: the right answer is the input itself.
loss_fn = nn.MSELoss()  # average squared difference between two pictures
both = [*encoder.parameters(), *decoder.parameters()]  # the weights of both halves
optimizer = torch.optim.Adam(both, lr=0.004)  # decides the size of each nudge
losses = []  # a diary of the training for the web page

for epoch in range(150):  # see every training picture 150 times
    for batch in images[train][torch.randperm(1400)].split(50):  # take 50 pictures at a time
        rebuilt = decoder(encoder(batch))  # squeeze, then rebuild
        loss = loss_fn(rebuilt, batch)  # compare the copy with the original
        optimizer.zero_grad()  # forget the previous nudges
        loss.backward()  # work out how each weight caused the mistake
        optimizer.step()  # nudge both halves together
    losses.append(loss.item())  # write the last loss of this round in the diary

error = loss_fn(decoder(encoder(images[test])), images[test]).item()  # check on unseen pictures
print(f"Loss {losses[0]:.3f} to {losses[-1]:.3f}, {error:.3f} on unseen pictures")  # show the result
