import torchattacks

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def fgsm_attack(model, epsilon=0.3):
    atk = torchattacks.FGSM(model, eps=epsilon)
    atk.set_normalization_used(mean=[MNIST_MEAN], std=[MNIST_STD])
    return atk


def pgd_attack(model, epsilon=0.3, alpha=2/255, steps=40):
    atk = torchattacks.PGD(model, eps=epsilon, alpha=alpha, steps=steps)
    atk.set_normalization_used(mean=[MNIST_MEAN], std=[MNIST_STD])
    return atk


def evaluate_attack(model, attack, test_loader, device, max_batches=None):
    """
    Evaluate model accuracy under attack.
    """

    model.eval()

    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(test_loader):

        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device)
        labels = labels.to(device)

        adv_images = attack(images, labels)

        outputs = model(adv_images)
        _, predicted = outputs.max(1)

        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return 100.0 * correct / total
