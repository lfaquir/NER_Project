def word2features(sent, i):
    word = sent[i]

    features = {
        'word.lower()': word.lower(),
        'word[-3:]': word[-3:],
        'word[-2:]': word[-2:],
        'isupper': word.isupper(),
        'istitle': word.istitle(),
        'isdigit': word.isdigit(),
    }

    # contexte (mot précédent)
    if i > 0:
        word1 = sent[i-1]
        features.update({
            '-1:word.lower()': word1.lower(),
            '-1:istitle': word1.istitle(),
            '-1:isupper': word1.isupper(),
        })
    else:
        features['BOS'] = True  # début de phrase

    # contexte (mot suivant)
    if i < len(sent)-1:
        word1 = sent[i+1]
        features.update({
            '+1:word.lower()': word1.lower(),
            '+1:istitle': word1.istitle(),
            '+1:isupper': word1.isupper(),
        })
    else:
        features['EOS'] = True  # fin de phrase

    return features