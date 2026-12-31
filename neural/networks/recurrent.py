import torch  # the library that does the math
from torch import nn  # ready-made network layers

torch.manual_seed(0)  # same random numbers on every run

# The data: 19 words to learn letter by letter. A dot marks the end.
days = "monday tuesday wednesday thursday friday saturday sunday"  # the seven days
months = "january february march april may june july august"  # the first eight months
months += " september october november december"  # and the last four
words = (days + " " + months).split()  # one list of 19 words
letters = ".abcdefghijklmnopqrstuvwxyz"  # every symbol the network knows
number = {letter: i for i, letter in enumerate(letters)}  # letter to number: a is 1, b is 2


class LetterRNN(nn.Module):  # a network that reads one letter at a time
    def __init__(self, size=24):  # size: how many numbers the memory holds
        super().__init__()  # required setup for every PyTorch network
        self.size = size  # remember the memory size
        self.read = nn.Linear(27, size)  # weights for the new letter
        self.remember = nn.Linear(size, size)  # weights for the old memory
        self.predict = nn.Linear(size, 27)  # memory to a score for each next letter

    def forward(self, word):  # word: a list of letter numbers
        memory = torch.zeros(self.size)  # start with an empty memory
        scores = []  # one prediction per letter goes here
        for letter in word:  # the loop is what makes it recurrent
            x = torch.eye(27)[letter]  # 27 zeros with a single 1 at this letter
            memory = torch.tanh(self.read(x) + self.remember(memory))  # mix new letter and old memory
            scores.append(self.predict(memory))  # guess the next letter from the memory
        return torch.stack(scores)  # all predictions together


# The training
model = LetterRNN()  # build the network
loss_fn = nn.CrossEntropyLoss()  # big when the true next letter got a low score
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # decides the size of each nudge
losses = []  # a diary of the training for the web page

for epoch in range(120):  # read the whole list 120 times
    total = 0  # the mistakes of this round
    for word in words:  # one word at a time
        ids = [number[letter] for letter in word + "."]  # "may." becomes [13, 1, 25, 0]
        scores = model(ids[:-1])  # read m, a, y
        loss = loss_fn(scores, torch.tensor(ids[1:]))  # should have said a, y, dot
        optimizer.zero_grad()  # forget the previous nudges
        loss.backward()  # trace the mistake back through every letter
        optimizer.step()  # nudge the weights
        total += loss.item()  # add up the mistakes
    losses.append(total / len(words))  # write the average in the diary

chances = model([number[c] for c in "mar"])[-1].softmax(dim=0)  # what comes after "mar"?
print(f"After 'mar': {letters[chances.argmax()]} with {chances.max():.0%}")  # show the result
