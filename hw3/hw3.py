from scipy.linalg import eigh
import numpy as np
import matplotlib.pyplot as plt
import math
import random

def load_and_center_dataset(filename):
    """
    Load dataset from .npy file and center it by subtracting the mean.

    Args:
        filename (str): Path to the .npy file

    Returns:
        numpy.ndarray: Centered dataset (n x d matrix)
    """
    x = np.load(filename)
    centered_dataset = x - np.mean(x, axis=0)
    return centered_dataset

def get_covariance(dataset):
    """
    Calculate the sample covariance matrix of the dataset.

    Args:
        dataset (numpy.ndarray): Centered dataset (n x d matrix)

    Returns:
        numpy.ndarray: Covariance matrix (d x d matrix)
    """
    n = len(dataset)
    covariance = np.dot(np.transpose(dataset), dataset) / (n - 1)
    return covariance

def get_eig(S, k):
    """
    Get the k largest eigenvalues and corresponding eigenvectors.

    Args:
        S (numpy.ndarray): Covariance matrix (d x d)
        k (int): Number of largest eigenvalues/eigenvectors to return

    Returns:
        tuple: (Lambda, U) where Lambda is diagonal matrix of eigenvalues
               and U is matrix of corresponding eigenvectors as columns
    """
    d = S.shape[0]
    vals, vecs = eigh(S, subset_by_index=[d-k, d-1])
    
    # reverse to get descending order
    vals = vals[::-1]
    vecs = vecs[:, ::-1]
    
    # create diagonal matrix for eigenvalues
    Lambda = np.diag(vals)
    
    return Lambda, vecs

def get_eig_prop(S, prop):
    """
    Get eigenvalues and eigenvectors that explain more than prop proportion of variance.

    Args:
        S (numpy.ndarray): Covariance matrix (d x d)
        prop (float): Minimum proportion of variance to explain (0 <= prop <= 1)

    Returns:
        tuple: (Lambda, U) where Lambda is diagonal matrix of eigenvalues
               and U is matrix of corresponding eigenvectors as columns
    """
    # Calculate total variance (trace of S)
    total_variance = np.trace(S)
    limit = prop * total_variance
    
    # Get eigenvalues > limit
    # eigh returns eigenvalues in ascending order.
    vals, vecs = eigh(S, subset_by_value=[limit, np.inf])
    
    # Reverse to get descending order
    vals = vals[::-1]
    vecs = vecs[:, ::-1]
    
    # Strictly enforce > limit due to float precision or inclusivity
    # Since prompt says "all the eigenvalues/eigenvectors that explain MORE than a proportion p"
    mask = vals > limit
    vals = vals[mask]
    vecs = vecs[:, mask]

    Lambda = np.diag(vals)
    return Lambda, vecs

def project_and_reconstruct_image(image, U):
    """
    Project image to PCA subspace and reconstruct it back to original dimension.

    Args:
        image (numpy.ndarray): Flattened image vector (d x 1)
        U (numpy.ndarray): Matrix of eigenvectors (d x m)

    Returns:
        numpy.ndarray: Reconstructed image as flattened d x 1 vector
    """
    # Project: alpha = U.T @ x
    weights = np.dot(U.T, image)
    # Reconstruct: x_hat = U @ alpha
    reconstructed = np.dot(U, weights)
    return reconstructed

def project_reconstruct_with_gaussian_noise(image, U, sigma=0.1, seed=0):
    """
    Project image to PCA subspace, add Gaussian noise to coefficients, and reconstruct.

    Args:
        image (numpy.ndarray): Flattened image vector (d x 1)
        U (numpy.ndarray): Matrix of eigenvectors (d x m)
        sigma (float): Standard deviation of Gaussian noise to add to coefficients
        seed (int): Random seed for reproducibility
    Returns:        
        numpy.ndarray: Reconstructed image with noise as flattened d x 1 vector
    """
    weights = np.dot(U.T, image)
    
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, size=weights.shape)
    noisy_weights = weights + noise
    
    reconstructed = np.dot(U, noisy_weights)
    return reconstructed

def display_image(im_orig_fullres, im_orig, im_reconstructed):
    """
    Display three images side by side: original high-res, original, and reconstructed.

    Args:
        im_orig_fullres (numpy.ndarray): Original high-resolution image
        im_orig (numpy.ndarray): Original low-resolution image
        im_reconstructed (numpy.ndarray): Reconstructed image from PCA

    Returns:
        tuple: (fig, ax1, ax2, ax3) matplotlib figure and axes objects
    """

    # Please use the format below to ensure grading consistency
    fig, (ax1, ax2, ax3) = plt.subplots(figsize=(9,3), ncols=3)
    fig.tight_layout()

    ax1.set_title("Original High Res")
    # Reshape high-res if it's flattened
    if im_orig_fullres.ndim == 1:
        try:
            im_orig_fullres = im_orig_fullres.reshape(218, 178, 3)
        except ValueError:
            pass
            
    ax1.imshow(im_orig_fullres, aspect='equal') # High res might be 3 channel
    
    # Reshape to 60x50
    im2 = ax2.imshow(im_orig.reshape(60, 50), aspect='equal', cmap='gray')
    ax2.set_title("Original")
    
    im3 = ax3.imshow(im_reconstructed.reshape(60, 50), aspect='equal', cmap='gray')
    ax3.set_title("Reconstructed")
    
    fig.colorbar(im2, ax=ax2)
    fig.colorbar(im3, ax=ax3)

    return fig, ax1, ax2, ax3


# =============================================================================
# N-GRAM LANGUAGE MODEL FUNCTIONS
# =============================================================================

class NGramCharLM:
    """
    N-gram Character Language Model
    
    This class implements an n-gram character-level language model.
    Students should implement the missing methods.
    """
    
    def __init__(self, n=5):
        """
        Initialize the n-gram language model.
        
        Args:
            n (int): The order of the n-gram model (must be >= 1)
        """
        assert n >= 1, "n must be at least 1"
        self.n = n
        self.counts = {}  # dict[str, dict[str, int]] - context -> {char: count}
        self.vocab = set()  # set of all characters seen during training
        self.trained = False
    
    def fit(self, text: str):
        """
        Train the n-gram model on the given text.
        
        Args:
            text (str): Training text
            
        Returns:
            NGramCharLM: self (for method chaining)


        Examples:
        If n=3 and text="banana", then counts should look like:
        {
            ""   : {"b": 1},         # at i=0, ctx="", ch="b"
            "b"  : {"a": 1},         # at i=1, ctx="b", ch="a"
            "ba" : {"n": 1},         # at i=2, ctx="ba", ch="n"
            "an" : {"a": 2},         # at i=3,5, ctx="an", ch="a"
            "na" : {"n": 1}          # at i=4, ctx="na", ch="n"
        }

        If n=2 and text="abab", then counts should look like:
        {
            ""  : {"a": 1},          # at i=0, ctx="", ch="a"
            "a" : {"b": 2},          # at i=1,3, ctx="a", ch="b"
            "b" : {"a": 1}           # at i=2, ctx="b", ch="a"
        }

        Note: Context is always the last (n-1) characters before current position.
          For positions near the beginning, context may be shorter than (n-1).
        """
        self.vocab = set(text)
        self.counts = {}
        for i in range(len(text)):
            ctx = text[max(0, i - (self.n - 1)):i]
            ch = text[i]
            if ctx not in self.counts:
                self.counts[ctx] = {}
            self.counts[ctx][ch] = self.counts[ctx].get(ch, 0) + 1
        self.trained = True
        return self
    
    def _probs_for_context(self, context: str):
        """
        Get probability distribution over next characters for a given context.
        
        Args:
            context (str): The context string
            
        Returns:
            dict[str, float]: Dictionary mapping characters to probabilities
        """
        ctx = context[-(self.n - 1):] if len(context) >= self.n - 1 else context
        probs = {ch: 0.0 for ch in self.vocab}
        if ctx in self.counts:
            total = sum(self.counts[ctx].values())
            for ch, count in self.counts[ctx].items():
                probs[ch] = count / total
        return probs
    
    def prob(self, s: str) -> float:
        """
        Calculate the probability of a string.
        
        Args:
            s (str): String to calculate probability for
            
        Returns:
            float: Probability of the string
        """
        return math.exp(self.logprob(s))
    
    def logprob(self, s: str) -> float:
        """
        Calculate the log-probability of a string.
        
        Args:
            s (str): String to calculate log-probability for
            
        Returns:
            float: Log-probability of the string
        """
        lp = 0.0
        for i in range(len(s)):
            # Get context for character at position i
            ctx = s[max(0, i - (self.n - 1)):i]
            
            # Get probability of character given context
            p_next = self._probs_for_context(ctx).get(s[i], 0.0)
            
            if p_next <= 0.0:
                return float("-inf")
            
            lp += math.log(p_next)
        
        return lp
    
    def next_char_distribution(self, context: str):
        """
        Get the probability distribution over next characters for given context.
        
        Args:
            context (str): Context string
            
        Returns:
            dict[str, float]: Dictionary mapping characters to probabilities,
                            sorted by probability in descending order
        """
        d = self._probs_for_context(context)
        return dict(sorted(d.items(), key=lambda kv: -kv[1]))

    def generate(self, num_chars: int, seed: str = "") -> str:
        """
        Generate text using the trained model.

        Args:
            num_chars (int): Number of characters to generate
            seed (str): Initial string to start generation

        Returns:
            str: Generated text (seed + num_chars new characters)
        """
        out = list(seed)

        for _ in range(num_chars):
            # Get probability distribution for current context
            dist = self._probs_for_context("".join(out))

            if not dist:
                break

            # Extract characters and probabilities
            chars, probs = zip(*dist.items())

            # Cumulative sampling
            r = random.random()
            s = 0.0
            pick = chars[-1]  # fallback to last character

            for ch, p in zip(chars, probs):
                s += p
                if r <= s:
                    pick = ch
                    break

            out.append(pick)

        return "".join(out)

