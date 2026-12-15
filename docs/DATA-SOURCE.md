# Where the photos come from

The 40 photos come from **ExpDate**, by Ahmet Cagatay Seker and Sang Chul Ahn of the Korea Institute of Science
and Technology (KIST).

- Paper: A. C. Seker and S. C. Ahn, "A generalized framework for recognition of expiration dates on product packages
  using fully convolutional networks", *Expert Systems with Applications*, 2022, article 117310.
- Page: https://felizang.github.io/expdate/index_dataset.html
- Licence, as stated there: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It allows sharing and changes, with credit.
- Downloaded on 25 December 2026 from a copy at https://huggingface.co/datasets/dimun/ExpirationDate, file
  `Products-Real.zip`, SHA-256 `31dff6e0045ab6f4683c9e20b5dd04fedd751c174b681193744a013637e38da6`. That copy
  lists its licence as AFL 3.0. We follow the original authors' page.
- Part used: `Products-Real/evaluation`, 665 photos taken in shops.

**Our changes.** We renamed and re-saved the photos, blurred the date in 6 of them, and added the claim, the order
and the delivery date.

## What is real and what is ours

| Part | Real or ours |
| --- | --- |
| The product photo | Real |
| The printed date and its typed copy | Real, typed by the ExpDate authors |
| "The product I received was already expired." | Ours |
| The ₹400 order and the delivery date | Ours |
| The refund policy | Ours |
| The blur on 6 photos | Ours |

These are not real refund claims, and no product here was sold after its date. Never show a brand next to the word
"expired". Crop any example to the printed date.

## How the photos were chosen

The rules are in `configs/open_photos.yaml` and `src/refund_lab/open_photos.py`. They were set before any AI saw a photo.

1. Exactly one expiry date is marked, and it can be read in only one way. `04/05/2021` and `21.03.25` are left out.
2. The printed date is at least 22 pixels tall.
3. A photo with one date also has words such as "best before". A photo with two dates has an earlier second date.
4. The rest are shuffled with a fixed seed and taken in order. No photo was removed by hand.

An AI assistant compared the printed date in all 34 unblurred photos with its typed copy, and they matched.

## The right answers

The expiry date comes from ExpDate and the delivery date from our plan, so the policy gives one right answer:
17 full refunds, 17 rejections and 6 requests for more evidence. No labeller is needed. Half of the 40 claims are
true. Delivery is 1 to 30 days from the expiry date, so the date has to be read correctly.

## Limits

- Only one kind of complaint: expired products. It says nothing about torn seals, leaks or missing pieces.
- Most products are from Korean shops. The dates use ordinary digits, but Indian labels can look different.
- Clear dates only, so this is easier than real life. Dates like `21.03.25` would cause more mistakes.
- The dataset is public, so the model may have seen the photos before. The delivery dates are new.
- 6 dates are blurred by us, which isn't the same as a naturally bad photo.
