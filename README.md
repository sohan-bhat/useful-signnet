# useful-signnet

USEFUL upsampling, Nguyen et al. 2024, tested on SignNet, a NumPy CNN, with GTSRB 32x32 traffic signs. Accuracy in percent.

## Install

```sh
git clone https://github.com/sohan-bhat/signnet ../signnet   # GTSRB from kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign into ../signnet/data
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python numpy==1.26.4 pillow==11.0.0 pandas==2.2.3
git clone https://github.com/BigML-CS-UCLA/TADA.git tada
.venv/bin/python -m useful.prep
```

## Commands

```sh
./run.sh                               # runs jobs.txt in the background, 4 threads
tail -f runs/runner.log                # progress
touch runs/STOP                        # stop after the current epoch, ./run.sh resumes
.venv/bin/python -m useful.collect     # rebuild results/*.csv
/opt/anaconda3/bin/python -m tests.test_port
/opt/anaconda3/bin/python -m tests.check_tada 0 6
```

Built by [Sohan Bhat](https://sohanbhat.me/).
