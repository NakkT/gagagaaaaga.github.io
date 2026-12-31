import torch  # the library that does the math
from sklearn.datasets import load_digits  # 1,797 small scans of handwritten digits
from torch import nn  # ready-made network layers

torch.manual_seed(0)  # same random numbers on every run

# The data: 8 by 8 pixel pictures and the digit that each one shows.
digits = load_digits()  # load the pictures
images = torch.tensor(digits.images).float().unsqueeze(1) / 16  # brightness from 0 to 1
labels = torch.tensor(digits.target)  # the right answers, 0 to 9
order = torch.randperm(len(images))  # shuffle the pictures
train, test = order[:1400], order[1400:]  # learn from 1,400 and keep 397 for the exam

# The network: small filters slide over the picture and look for patterns.
model = nn.Sequential(  # run these layers in order
    nn.Conv2d(1, 8, kernel_size=3),  # slide 8 filters, each 3 by 3, over the picture
    nn.ReLU(),  # keep matches, turn negative values into 0
    nn.MaxPool2d(2),  # keep the strongest value in each 2 by 2 block
    nn.Flatten(),  # lay the 8 small maps out as one list of 72 numbers
    nn.Linear(72, 10),  # turn the 72 clues into a score for each digit
)  # end of the network

# The training
loss_fn = nn.CrossEntropyLoss()  # turns scores into chances and compares with the answer
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # decides the size of each nudge
losses = []  # a diary of the training for the web page

for epoch in range(30):  # see every training picture 30 times
    for batch in train[torch.randperm(1400)].split(50):  # take 50 pictures at a time
        loss = loss_fn(model(images[batch]), labels[batch])  # guess, then measure the mistake
        optimizer.zero_grad()  # forget the previous nudges
        loss.backward()  # work out how each weight caused the mistake
        optimizer.step()  # nudge filters and weights
    losses.append(loss.item())  # write the last loss of this round in the diary

guess = model(images[test]).argmax(dim=1)  # the digit with the highest score
accuracy = (guess == labels[test]).float().mean().item()  # share of right answers
print(f"{accuracy:.1%} right on pictures it never saw")  # show the result
