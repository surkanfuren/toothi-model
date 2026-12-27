# toothi: 3D teeth from a panoramic X-ray

The model behind [toothi.es](https://toothi.es). It takes one flat panoramic dental X-ray, outlines and numbers the teeth, and estimates their 3D shape. This repo has the trained model, the training code, the X-ray simulator, the data preparation and the accuracy tests. The website itself is not part of it.

The depth is an estimate: a flat X-ray doesn't show it. This is research code, not a medical device, and not for diagnosis.

Want to help? See [CONTRIBUTING.md](CONTRIBUTING.md).

**Licences:** the code is [MIT](LICENSE). The trained model is [CC BY-NC-SA 4.0](LICENSE-MODEL), because it learned from the ToothFairy3 scans: no commercial use, and credit is required.

## Try it

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m toothi.predict --model runs/real/best.pt --image xray.jpg --out mouth.glb

`mouth.glb` holds one 3D shape per tooth, named by its number (FDI, 11 to 48), and opens in any 3D viewer that reads `.glb`. The command also prints how sure the model is of each tooth. The X-ray must be a panoramic one, at least 600 pixels wide. The Panoramic Dental Xray Dataset below has openly licensed ones.

Run the code tests with `python -m pytest tests`.

## The current model

The current model, `runs/real/best.pt`, learned only from real data on Kaggle's free GPU: 352 mouths from ToothFairy3 and 34 real X-rays with outlined teeth. The run stopped with a memory error after 80 of 100 rounds. The model is the best one saved, from round 76.

Measured on data it never saw:

- 9 real X-rays: 99% of the teeth are in the right place with the right number. This says nothing about depth, because there is no 3D scan of these people. They come from the same source as the training X-rays, so expect less on images from other machines.
- 14 real X-rays with 429 teeth: the sharp outlines overlap 93.0% with the hand-drawn ones (Dice) and are 0.31 mm off on average. With the 3D network's own outlines it was 91.0% and 0.41 mm. Of these X-rays, 5 were used for tuning before. On the other 9 alone it is 92.4%, before 90.2%. Making the X-ray sharper or raising its contrast first did not help, and neither did a second look at each tooth zoomed in.
- 64 real mouths, from X-rays simulated from their scans: 58% overlap with the true 3D teeth, and surfaces 0.66 mm off on average. Without `shape.py` it is 61% and 0.61 mm, but that depth does not carry over to real X-rays. The edge setting in `shape.py` was chosen on 22 of these mouths. The storage format allows about 90%.
- 8 broken teeth in two of those mouths, checked before `shape.py` was added: 3 are drawn well, 3 only in part, 2 are missed. None is filled in to a normal tooth.

To train on a computer without a strong GPU, add `--small` (half size).

## Data and accuracy test

- `toothi/panoramic.py` makes a panoramic X-ray from a 3D scan, plus the exact outline of every tooth.
- `toothi/metrics.py` scores a predicted 3D mouth against the real one: overlap, surface distance in mm, missed and invented teeth, and how much of the error is depth.
- `toothi/prepare.py` runs a ToothFairy3 folder through the simulator and holds back about 15% of scans for the final test and 10% for tuning. The choice depends only on the scan's name.
- `prepare_data.ipynb` does the same on Kaggle. Add the ToothFairy3 data as a **private** dataset: its license is CC BY-NC-SA 4.0 (non-commercial).

- `toothi/real.py` adds real X-rays with outlined teeth: 60 images in `Secondpart.rar` of the [Panoramic Dental Xray Dataset](https://data.mendeley.com/datasets/73n3kz2k4k/3) (CC BY 4.0, credit the authors). 12 have mistakes in their tooth names and are left out. They have no 3D truth, so they teach outlines, numbers and position, not depth.

`--data` can also be the downloaded ToothFairy3 `.zip`. It is about 30 GB, and scans are taken out one at a time, so it never has to be unpacked.

First try five scans:

    python -m toothi.prepare --data /path/to/ToothFairy3 --out prepared --limit 5
    python -m toothi.real --data data/xrays --out prepared

X-rays and scans (`data/`, `prepared/`) stay out of git: they are personal or belong to their datasets.

## Training

- `toothi/model.py` is one network that outlines and numbers the teeth in the X-ray and predicts their 3D shape.
- `toothi/train.py` trains it, saves after every pass through the data and carries on from the last save.
- `toothi/shape.py` works out each tooth's depth from its outline, number and neighbours. Depth read straight from the X-ray only held on simulated X-rays: on real ones every upper front root came out upright. `toothi/train_shape.py` teaches it from the prepared scans, without a GPU, and stores it in the model file.
- `toothi/outline.py` draws the outline of each tooth from the X-ray at twice the size (960 x 512). `toothi/train_outline.py` teaches it from 598 X-rays by Humans in the Loop ([Teeth Segmentation](https://www.kaggle.com/datasets/humansintheloop/teeth-segmentation-on-dental-x-ray-images), CC0) and then from the 34 carefully outlined ones, and saves it as `outline.pt` beside the model. It is used for real X-rays only.
- `toothi/predict.py` turns an X-ray into a `.glb` file, or scores a model on the held-back scans.
- `train_on_kaggle.ipynb` runs training and scoring on Kaggle. Use the output of `prepare_data.ipynb` as input.

## Known limits

- Depth is typical for a tooth with that outline, not measured from the patient. A flat X-ray does not show it.
- Nothing made up is used for training. Only the automatic code tests use a drawn mouth with known answers.
- The X-ray source follows the fitted dental arch, not a specific machine's path. There is no spine shadow and no scatter.
- In ToothFairy3, almost only the scans named F (63 of them) show complete upper teeth. Teeth that lose just a root tip at the edge of the scan are kept. `report.json` lists which jaws are usable in each scan.
- On Kaggle, a data-loading process was killed for lack of memory in round 81. Lower its memory use before the next long run.
- Only teeth are predicted.
- Images are saved without pixel noise. That is added during training.
