import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms



def get_data_loader(training = True):
    """
    INPUT: 
        An optional boolean argument (default value is True for training dataset)

    RETURNS:
        Dataloader for the training set (if training = True) or the test set (if training = False)
    """
    custom_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    data_set = datasets.FashionMNIST('./data', train=training,
                                      download=True, transform=custom_transform)
    loader = torch.utils.data.DataLoader(data_set, batch_size=64, shuffle=training)
    return loader



def build_model():
    """
    INPUT: 
        None

    RETURNS:
        An untrained neural network model
    """
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 128),
        nn.LeakyReLU(0.01),
        nn.Linear(128, 64),
        nn.LeakyReLU(0.01),
        nn.Linear(64, 10)
    )
    return model



def build_deeper_model():
    """
    INPUT: 
        None

    RETURNS:
        An untrained neural network model
    """
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 256),
        nn.LeakyReLU(0.01),
        nn.Linear(256, 128),
        nn.LeakyReLU(0.01),
        nn.Linear(128, 64),
        nn.LeakyReLU(0.01),
        nn.Linear(64, 32),
        nn.LeakyReLU(0.01),
        nn.Linear(32, 10)
    )
    return model



def train_model(model, train_loader, criterion, T):
    """
    INPUT: 
        model - the model produced by the previous function
        train_loader  - the train DataLoader produced by the first function
        criterion   - cross-entropy 
        T - number of epochs for training

    RETURNS:
        None
    """
    opt = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    model.train()

    for epoch in range(T):
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            opt.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            opt.step()

            total_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / total
        accuracy_pct = 100.0 * correct / total
        print(f"Train Epoch: {epoch} Accuracy: {correct}/{total}({accuracy_pct:.2f}%) Loss: {avg_loss:.3f}")



def evaluate_model(model, test_loader, criterion, show_loss = True):
    """
    INPUT: 
        model - the the trained model produced by the previous function
        test_loader    - the test DataLoader
        criterion   - cross-entropy 

    RETURNS:
        None
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy_pct = 100.0 * correct / total

    if show_loss:
        print(f"Average loss: {avg_loss:.4f}")
    print(f"Accuracy: {accuracy_pct:.2f}%")



def predict_label(model, test_images, index):
    """
    INPUT: 
        model - the trained model
        test_images   -  a tensor. test image set of shape Nx1x28x28
        index   -  specific index  i of the image to be tested: 0 <= i <= N - 1

    RETURNS:
        None
    """
    class_names = ['T-shirt/top','Trouser','Pullover','Dress','Coat',
                   'Sandal','Shirt','Sneaker','Bag','Ankle Boot']

    model.eval()
    with torch.no_grad():
        logits = model(test_images)
    prob = F.softmax(logits, dim=1)
    image_prob = prob[index]

    top3_prob, top3_idx = torch.topk(image_prob, 3)
    for i in range(3):
        print(f"{class_names[top3_idx[i].item()]}: {top3_prob[i].item() * 100:.2f}%")


if __name__ == '__main__':
    criterion = nn.CrossEntropyLoss()

    train_loader = get_data_loader()
    print(type(train_loader))
    print(train_loader.dataset)

    test_loader = get_data_loader(False)

    model = build_model()
    print(model)

    train_model(model, train_loader, criterion, 5)
    evaluate_model(model, test_loader, criterion, show_loss=True)

    test_images = next(iter(test_loader))[0]
    predict_label(model, test_images, 1)
