import random  # to make up sentences

import torch  # the library that does the math
from torch import nn  # ready-made network layers

torch.manual_seed(11)  # same random numbers on every run
random.seed(0)  # the same for the made-up sentences

# The data: in "the cat dropped the ball because it was hungry", who was hungry?
animals = "cat dog horse rabbit".split()  # things that can feel
objects = "ball box cup lamp".split()  # things that cannot
verbs = "dropped found liked followed".split()  # what happened
feelings = "hungry tired scared happy".split()  # words that fit an animal
features = "broken heavy empty cheap".split()  # words that fit an object
vocab = "the because it was".split() + animals + objects + verbs + feelings + features  # all words
number = {word: i for i, word in enumerate(vocab)}  # word to number


def make_sentence():  # returns 9 words and the noun that the last word is about
    pair = [random.choice(animals), random.choice(objects)]  # one animal, one object
    random.shuffle(pair)  # either one can come first
    ending = random.choice(feelings + features)  # the clue at the end
    kind = animals if ending in feelings else objects  # which kind does the clue fit?
    answer = pair[0] if pair[0] in kind else pair[1]  # pick the noun of that kind
    text = f"the {pair[0]} {random.choice(verbs)} the {pair[1]} because it was {ending}"  # fill in
    return [number[word] for word in text.split()], number[answer]  # words as numbers


class Attention(nn.Module):  # lets every word look at every other word
    def __init__(self, size):  # size: how many numbers describe a word
        super().__init__()  # required setup for every PyTorch network
        self.query = nn.Linear(size, size)  # what is this word looking for?
        self.key = nn.Linear(size, size)  # what does this word offer?
        self.value = nn.Linear(size, size)  # what does it hand over?

    def forward(self, x):  # x: one row of numbers per word
        q, k, v = self.query(x), self.key(x), self.value(x)  # make all three for each word
        match = q @ k.transpose(-2, -1) / x.shape[-1] ** 0.5  # compare every query with every key
        self.weights = match.softmax(dim=-1)  # attention: each row adds up to 1
        return self.weights @ v  # each word collects a blend of the values


class Transformer(nn.Module):  # the whole network
    def __init__(self, size=16):  # 16 numbers per word
        super().__init__()  # required setup again
        self.word = nn.Embedding(len(vocab), size)  # a list of 16 numbers for each word
        self.place = nn.Embedding(9, size)  # and one for each position in the sentence
        self.attend = Attention(size)  # the looking part
        self.think = nn.Sequential(  # the thinking part: a small feedforward network
            nn.Linear(size, 32),  # 16 numbers into 32 neurons
            nn.ReLU(),  # turn negative values into 0
            nn.Linear(32, size),  # and back to 16 numbers
        )  # end of the thinking part
        self.answer = nn.Linear(size, len(vocab))  # a score for every word it could answer

    def forward(self, sentence):  # sentence: word numbers
        x = self.word(sentence) + self.place(torch.arange(9))  # meaning plus position
        x = x + self.attend(x)  # add what each word learned from the others
        x = x + self.think(x)  # then let each word digest it alone
        return self.answer(x[..., -1, :])  # read the answer off the last word


# The training
model = Transformer()  # build the network
loss_fn = nn.CrossEntropyLoss()  # big when the right noun got a low score
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)  # decides the size of each nudge
losses = []  # a diary of the training for the web page

for step in range(600):  # 600 rounds
    batch = [make_sentence() for _ in range(64)]  # 64 fresh sentences
    sentences = torch.tensor([words for words, _ in batch])  # the words
    answers = torch.tensor([answer for _, answer in batch])  # the right nouns
    loss = loss_fn(model(sentences), answers)  # guess, then measure the mistake
    optimizer.zero_grad()  # forget the previous nudges
    loss.backward()  # work out how each weight caused the mistake
    optimizer.step()  # nudge every weight
    losses.append(loss.item())  # write the loss in the diary

checks = [make_sentence() for _ in range(1000)]  # 1,000 more random sentences
guess = model(torch.tensor([words for words, _ in checks])).argmax(dim=1)  # its answers
correct = (guess == torch.tensor([answer for _, answer in checks])).float().mean()  # share right
print(f"{correct:.1%} right on 1,000 random sentences")  # show the result
