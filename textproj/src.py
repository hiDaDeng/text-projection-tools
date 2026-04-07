from gensim.models import KeyedVectors
import numpy as np
import re
import jieba
from typing import Union



URL_PATTERN = re.compile(
    r'https?://[^\s]+|'
    r'www\.[^\s]+|'
    r'[a-zA-Z0-9][-a-zA-Z0-9]*\.(?:com|net|org|gov|cn|io|app|me|edu|mil)'
    r'[/\w\d\.\?\=\&\%\#\-\_\~\:\@\+]*',
    re.IGNORECASE
)


DIGIT_PATTERN = re.compile(r'\d+\.?\d*')


CHINESE_CHARS = r'\u4e00-\u9fff'
CHINESE_PUNCTUATION = r'，。！？；：""\'\'（）【】《》、·…—'
CHINESE_KEEP_PATTERN = re.compile(
    f'[^{CHINESE_CHARS}a-zA-Z0-9\\s{CHINESE_PUNCTUATION}]'
)


ENGLISH_PUNCTUATION = r'.,!?;:"\'()[]{}…-'
ENGLISH_KEEP_PATTERN = re.compile(
    f'[^a-zA-Z0-9\\s{ENGLISH_PUNCTUATION}]'
)




def clean_text(text: str, lang: str = "chinese") -> str:
    """
    Perform standardized text cleaning based on the specified language.

    General processing steps:
        1. Convert text to lowercase (for English normalization)
        2. Remove URL links
        3. Normalize numbers to a unified placeholder:
           "数字" for Chinese or "NUMBER" for English
        4. Remove noise characters and keep only the allowed character set
           for the specified language

    Args:
        text (str): Raw input text
        lang (str): Language identifier, either "chinese" (default)
            or "english"

    Returns:
        str: Cleaned and normalized text
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.lower()

    cleaned = URL_PATTERN.sub('', cleaned)

    number_placeholder = "数字" if lang == "chinese" else "NUMBER"
    cleaned = DIGIT_PATTERN.sub(number_placeholder, cleaned)

    if lang == "chinese":
        cleaned = CHINESE_KEEP_PATTERN.sub('', cleaned)
        cleaned = re.sub(r'([\u4e00-\u9fff])\s+([\u4e00-\u9fff])', r'\1\2', cleaned)
    elif lang == "english":
        cleaned = ENGLISH_KEEP_PATTERN.sub('', cleaned)
        cleaned = re.sub(r'([a-zA-Z])\s+([a-zA-Z])', r'\1 \2', cleaned)
    else:
        raise ValueError(f"Unsupported language: {lang}. Supported: 'chinese', 'english'")

    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()




def preprocess_line(line: str, lang: str = 'chinese', stopwords=None) -> list:
    line = re.sub(r'\s+', ' ', line.strip())

    if lang == 'chinese':
        line = re.sub(r'\d+', '数字', line)  # Use "数字" as the number placeholder for Chinese
        words = jieba.lcut(line)
    elif lang == 'english':
        line = re.sub(r'\b\d+\b', ' _num_ ', line)  # Use "_num_" as the number placeholder for English
        words = line.split()
    else:
        raise ValueError(f"Unsupported language: {lang}")

    if stopwords:
        words = [w for w in words if w not in stopwords]
    words = [w for w in words if len(w) > 1]

    return [w.lower() for w in words]



def project_text(model: KeyedVectors, text: str, axis: Union[np.ndarray, list, tuple], lang: str = 'chinese', cosine: bool = False) -> float:
    """
    Compute the projection of a text onto a concept-axis vector in the embedding space.

    Args:
        model (KeyedVectors): KeyedVectors of the language model.
        text: Input text string.
        lang: Language, either "chinese" or "english"; default is "chinese".
        axis: Concept-axis vector.
        cosine (bool, optional): Whether to use cosine similarity as the projection value.
            Defaults to False, in which case the function returns the projection of the
            text onto the axis. If True, it returns the cosine similarity between the
            text and the axis.

    Returns:
        float: The projection value of the text on the concept axis. Returns np.nan
        if the value cannot be computed.
    """

    if isinstance(axis, np.ndarray):
        vec_axis = axis
    elif isinstance(axis, list) or isinstance(axis, tuple):
        try:
            vec_axis = model.get_mean_vector(axis)
        except KeyError:
            # If the list is empty or the words are not in the model,
            # get_mean_vector may raise an error.
            return np.nan
    else:
        # Invalid axis type
        return np.nan

    if np.linalg.norm(vec_axis) == 0:
        return np.nan

    words = preprocess_line(line=text, lang=lang)
    valid_words = [w for w in words if w in model]

    if not valid_words:
        return np.nan

    result = 0
    for w in valid_words:
        vec_w = model[w]

        if cosine:
            res = np.dot(vec_w, vec_axis) / (np.linalg.norm(vec_w) * np.linalg.norm(vec_axis))
        else:
            res = np.dot(vec_w, vec_axis) / np.linalg.norm(vec_axis)
        result += res

    return result / len(valid_words)




def generate_concept_axis(model: KeyedVectors, poswords: list, negwords: list) -> np.ndarray:
    """
    Generate a concept-axis vector.

    Args:
        model (KeyedVectors): Pretrained word vectors.
        poswords (list): A list of positive anchor words representing one pole
            of the concept.
        negwords (list): A list of negative anchor words representing the
            opposite pole of the concept.

    Returns:
        np.ndarray: A normalized concept-axis vector representing the direction
        from the negative pole to the positive pole.
    """
    # Compute the mean vectors of the two poles
    pos_vector = model.get_mean_vector(poswords)
    neg_vector = model.get_mean_vector(negwords)

    # Construct the concept axis
    concept_axis = pos_vector - neg_vector

    # Check whether the result is a zero vector
    norm = np.linalg.norm(concept_axis)
    if norm == 0:
        raise ValueError("Concept axis is a zero vector. Check input words for redundancy or similarity.")

    # Normalize the vector
    concept_axis_normalized = concept_axis / norm

    return concept_axis_normalized




########################### WEPA #########################################


# To cache NumPy arrays, first define a helper function
# that converts an array into a hashable tuple.
def _array_hash(arr):
    """Convert a NumPy array into a hashable tuple."""
    return tuple(arr.flatten())


# Use a class to manage the cache and avoid modifying NumPy built-in types.
class ConceptAxisCache:
    def __init__(self):
        self.cache = {}

    def get_cached_axis(self, model, poswords, negwords):
        # Create the cache key
        key = (
            _array_hash(model.vectors[0]) if hasattr(model, 'vectors') else id(model),
            tuple(poswords),
            tuple(negwords)
        )

        # Check whether the axis is already cached
        if key not in self.cache:
            # Compute and cache the concept axis
            self.cache[key] = generate_concept_axis(
                model=model,
                poswords=poswords,
                negwords=negwords
            )

        return self.cache[key]


# Create a global cache instance
_concept_axis_cache = ConceptAxisCache()




def wepa(model: KeyedVectors, text: str, poswords: list, negwords: list, lang: str = 'chinese', cosine: bool = False) -> float:
    """
    Calculate the projection score of a text on a conceptual axis
    (optimized version with internal automatic caching).

    Parameters:
        model (KeyedVectors): The KeyedVectors object from the language model.
        text (str): A single text string to be analyzed.
        poswords (list): List of positive anchor words defining one pole of the axis.
        negwords (list): List of negative anchor words defining the opposite pole.
        lang (str): Language specification, supporting 'chinese' or 'english'.
            Defaults to 'chinese'.
        cosine (bool): Whether to use cosine similarity for the projection
            calculation. Defaults to False.

    Returns:
        float: The WEPA projection score.
    """
    # Compute the concept axis using the caching mechanism
    axis_vec = _concept_axis_cache.get_cached_axis(model, poswords, negwords)

    # Process a single text input
    text = clean_text(text=text, lang=lang)
    proj_score = project_text(model=model, text=text, axis=axis_vec, lang=lang, cosine=cosine)
    return proj_score




def cosine_sim(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)


def get_vec(word, model):
    if word in model:
        return model[word]

    # For out-of-vocabulary words, try using the mean vector of known characters
    chars = [c for c in word if c in model]
    if chars:
        return np.mean([model[c] for c in chars], axis=0)
    return None




def group_similarity(words, model):
    """
    Compute the average pairwise cosine similarity within a word group.

    Args:
        words (list): A list of words from the same axis pole or semantic group.
        model (KeyedVectors): KeyedVectors of the language model.

    Returns:
        float | None: The mean pairwise cosine similarity among all valid word
        vectors in the group. Returns None if fewer than two valid vectors are
        available.
    """
    vecs = [get_vec(w, model) for w in words if get_vec(w, model) is not None]
    if len(vecs) < 2:
        return None

    sims = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            sims.append(cosine_sim(vecs[i], vecs[j]))
    return np.mean(sims)


def cross_similarity(pos_words, neg_words, model):
    """
    Compute the average cosine similarity between two word groups.

    Args:
        pos_words (list): A list of words from the positive pole or first group.
        neg_words (list): A list of words from the negative pole or second group.
        model (KeyedVectors): KeyedVectors of the language model.

    Returns:
        float | None: The mean cosine similarity between all valid vector pairs
        across the two groups. Returns None if either group has no valid vectors.
    """
    pos_vecs = [get_vec(w, model) for w in pos_words if get_vec(w, model) is not None]
    neg_vecs = [get_vec(w, model) for w in neg_words if get_vec(w, model) is not None]

    if not pos_vecs or not neg_vecs:
        return None

    sims = []
    for pv in pos_vecs:
        for nv in neg_vecs:
            sims.append(cosine_sim(pv, nv))
    return np.mean(sims)