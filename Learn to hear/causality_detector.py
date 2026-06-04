import numpy as np

def gaussian_kl(mu1, std1, mu0, std0, eps=1e-12):
    std0 = np.maximum(std0, eps)
    std1 = np.maximum(std1, eps)

    return (
        np.log(std0 / std1)
        + (std1**2 + (mu1 - mu0)**2) / (2 * std0**2)
        - 0.5
    )

def mutual_information_binary(x, y, eps=1e-12):
    x = np.asarray(x).astype(int)
    y = np.asarray(y).astype(int)

    N = len(x)

    # joint probabilities
    p00 = np.mean((x == 0) & (y == 0))
    p01 = np.mean((x == 0) & (y == 1))
    p10 = np.mean((x == 1) & (y == 0))
    p11 = np.mean((x == 1) & (y == 1))

    P = np.array([[p00, p01],
                  [p10, p11]])

    # marginals
    Px = P.sum(axis=1)
    Py = P.sum(axis=0)

    I = 0.0

    for i in range(2):
        for j in range(2):
            pxy = P[i, j]

            if pxy > 0:
                I += pxy * np.log(pxy / (Px[i] * Py[j] + eps))

    return I

class CausalityDetector:
    def __init__(self):
        pass

    def set(self, data):
        data = np.asarray(data)
        self.data = data.reshape(data.shape[0], -1)
        self.mean = np.mean(self.data, axis=0)
        self.std = np.std(self.data, axis=0)
        return self

    def median_detect(self, anchor_index=0):
        condition = self.data[:, anchor_index] > np.median(self.data[:, anchor_index])
        restricted_data = self.data[condition]
        restricted_mean = np.mean(restricted_data, axis=0)
        restricted_std = np.std(restricted_data, axis=0)
        kl_divergence = [ gaussian_kl(restricted_mean[i], restricted_std[i], self.mean[i], self.std[i]) for i in range(self.data.shape[1])]
        return np.array(kl_divergence)

    def binary_detect(self, anchor_index=0, threshold=None):
        if threshold is None:
            threshold = np.median(self.data, axis=0)
        binary_data = self.data > threshold
        counts = np.sum(binary_data, axis=0)
        condition = binary_data[:, anchor_index] > 0
        restricted_data = binary_data[condition]
        restricted_counts = np.sum(restricted_data, axis=0)
        distance = np.abs(2*restricted_counts - counts)
        return distance

if __name__ == "__main__":
    data = np.random.rand(100, 5)
    detector = CausalityDetector()
    detector.set(data)
    kl_divergence = detector.median_detect()
    print("KL divergence for each feature (median detect):", kl_divergence)
    kl_divergence_binary = detector.binary_detect()
    print("KL divergence for each feature (binary detect):", kl_divergence_binary)