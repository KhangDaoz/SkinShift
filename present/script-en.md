# SkinShift · English presentation script

[Open the English slides](SkinShift-deck-en.pdf)

## Research question

### Slide 1 · SkinShift

Hello everyone. I’m Trần Trung Hiếu from Group three. Our project, SkinShift, asks a simple question. Can a model trained on dermoscopic images recognize skin lesions in phone photos?

### Slide 2 · Talk outline

I’ll start with the problem, explain how we tested it, and then show what we found.

### Slide 3 · Two ways to photograph a lesion

These images belong to the same lesion class. On the left, a dermoscope gives us a close-up with controlled lighting. On the right, the phone photo shows more skin around the lesion.

### Slide 4 · Earlier studies

Earlier studies found that accuracy can drop when the images change. They also found that clinical information can help models classify phone photos.

### Slide 5 · Our questions

Our source model learned from dermoscopic images. Our target model learned from phone photos. How big is the gap on the same phone photos? We also tested the role of clinical data, the choice of network, and how often the model’s list included the right label.

## Methods

### Slide 6 · Domain shift and image features

Here, **domain shift** means training on dermoscopic images and testing on phone photos. We used four pretrained networks, or backbones, to extract image features. We kept their weights fixed and used PCA to reduce the number of features.

### Slide 7 · How we scored the models

We tested five classifiers. **Balanced accuracy** tells us how often a model is correct, giving each class equal weight. When the model suggests several labels, **coverage** tells us how often the correct label is on that list.

### Slide 8 · The two datasets

For the five shared classes, HAM had about nine thousand eight hundred dermoscopic images and PAD had about two thousand three hundred phone photos. The AK/SCC class made up just three point four percent of HAM but about forty percent of PAD.

### Slide 9 · From image to prediction

We combined image features with age and lesion location. We split HAM by lesion and PAD by patient. That way, photos of the same PAD patient stayed together.

### Slide 10 · Three experiments

All three experiments used the same **four hundred and fifty-eight test photos from two hundred and seventy-five patients**. We compared source and target models, then tested the value of clinical data. For calibration, we used four hundred and fifty-nine separate PAD photos to set thresholds for the list of labels.

## Results

### Slide 11 · The gap on phone photos

Look at the last row. With SigLIP two, the model trained on phone photos scored **seventy-eight percent**. The model trained on dermoscopic images scored **forty-six point six percent** on those same photos. Across all four backbones, the source models scored about twenty-four percent to fifty-three percent lower than the target models.

### Slide 12 · Comparing the backbones

The test set had only ten MEL photos. When we left this class out and used the same classifier, all six confidence intervals included zero. We couldn’t reliably rank the four backbones.

### Slide 13 · Clinical data helped

Adding age and lesion location raised the source model’s balanced accuracy from forty-two point two percent to forty-six point six percent. That’s a gain of **four point four percentage points**. When we trained on PAD, we could also use symptoms, and the gain was eight points. We saw no clear extra benefit on blurry photos.

### Slide 14 · Did the list include the right label?

With the same LAC threshold, the correct label was on the list for ninety-one percent of dermoscopic images and only **fifty-nine point two percent** of phone photos. After we set a threshold for each class using PAD photos, coverage reached ninety point six percent. The list then had about three of the five labels per photo.

### Slide 15 · Where the model went wrong

The SigLIP two source model correctly identified just **nine of one hundred and eighty-four AK/SCC photos**. Of the forty-four SCC photos, the model labeled twenty-four as BCC and seventeen as BKL/SEK. Those seventeen were classified as benign.

## Conclusion

### Slide 16 · What we learned

Our models lost accuracy on phone photos. Clinical data helped, but the gap remained. Before using a model on phone photos, we need labeled examples from that setting to test its predictions and check its coverage.

### Slide 17 · Questions

Thank you for listening. I’m happy to answer your questions.
