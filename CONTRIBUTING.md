# Contributing

Bug reports, ideas and pull requests are welcome.

**Never post a patient's X-ray, or your own, in an issue or pull request.** They are public and can't be taken back. Describe the problem, and say which machine the X-ray came from if you know. For a picture, use an openly licensed X-ray, with a link to its source.

## Where help is most useful

- **X-rays from other machines.** The real X-rays used for training and testing come from two collections. Results on images from other machines have not been measured.
- **Real depth.** The 3D shape has only been scored on X-rays simulated from scans. Openly licensed pairs of a panoramic X-ray and a 3D scan of the same person would make a real test possible.
- **Upper front teeth.** The model can miss some of them. On an X-ray simulated from one ToothFairy3 scan (F_008), it misses two.
- **Broken teeth.** Of 8 in the test scans, 3 were drawn well, 3 only in part and 2 were missed.
- **A smaller model.** The two files are about 100 MB together. One that is as accurate and smaller would run on more devices.

## Ground rules

- Only real scans and real X-rays are used for training. Say where data comes from and under which licence. No private data.
- The model shows tooth shapes. It must not name diseases or suggest treatment.
- For a change to the model, give the scores before and after on the held-back data (see the README).

## Before you open a pull request

Run `python -m pytest tests`.

Code you contribute is shared under the MIT licence, and model files under CC BY-NC-SA 4.0.
