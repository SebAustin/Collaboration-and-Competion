# Quick Start Guide

## ✅ Environment Setup Complete!

Your Python environment has been successfully set up with all necessary dependencies and the Unity Tennis environment.

## What's Been Installed

### Python Environment
- **Location**: `./venv/`
- **Python Version**: 3.14.2
- **Jupyter Kernel**: "Python (drlnd_tennis)"

### Packages Installed
- PyTorch 2.9.1 (with MPS support for Apple Silicon)
- NumPy 2.3.5
- Matplotlib 3.10.8
- Unity ML-Agents (unityagents) 0.4.0
- Pandas 2.3.3
- SciPy 1.16.3
- Jupyter Notebook
- All other required dependencies

### Unity Environment
- **Tennis.app** - Downloaded and ready to use
- **Location**: `./Tennis.app/`

## How to Use

### 1. Activate the Virtual Environment

```bash
cd "/Users/shenry/Documents/Personal/Training/Project/Udacity/Deep Reinforcement Learning/Collaboration and Competition/p3_collab-compet"
source venv/bin/activate
```

### 2. Start Jupyter Notebook

```bash
jupyter notebook Tennis.ipynb
```

### 3. Select the Correct Kernel

In Jupyter, make sure to select the kernel: **"Python (drlnd_tennis)"**
- Click "Kernel" → "Change kernel" → "Python (drlnd_tennis)"

### 4. Run the Notebook

- The notebook is already configured to use `Tennis.app`
- Simply run the cells in order to:
  1. Initialize the environment
  2. Define the networks and agent
  3. Train the PPO agent
  4. Visualize results
  5. Watch the trained agents play

## Testing the Setup

You can verify everything is working by running:

```bash
source venv/bin/activate
python test_setup.py
```

You should see checkmarks (✓) for all components.

## Training Tips

1. **Training Time**: Expect 2-4 hours for training on CPU, less with GPU
2. **Environment Solving**: Target is average score ≥ 0.5 over 100 episodes
3. **Expected Episodes**: 1000-3000 episodes to solve
4. **Model Weights**: Will be saved as `checkpoint_actor.pth` and `checkpoint_critic.pth`
5. **Training Plot**: Will be saved as `training_scores.png`

## Troubleshooting

### If Unity Environment Fails to Start
- Make sure Tennis.app has execute permissions
- Try running: `chmod +x Tennis.app/Contents/MacOS/*`

### If Jupyter Kernel Not Found
- Run: `python -m ipykernel install --user --name=drlnd_tennis --display-name="Python (drlnd_tennis)"`

### If Import Errors Occur
- Make sure virtual environment is activated: `source venv/bin/activate`
- Verify installation: `python test_setup.py`

## Next Steps

1. Open `Tennis.ipynb` in Jupyter
2. Read through the implementation
3. Run the training (cells 1-13)
4. Monitor progress and results
5. After training, update `Report.md` with your results
6. Watch the trained agents play!

## File Structure

```
p3_collab-compet/
├── venv/                          # Virtual environment
├── Tennis.app/                    # Unity environment
├── Tennis.ipynb                   # Main training notebook
├── Report.md                      # Project report (update with results)
├── README.md                      # Project documentation
├── test_setup.py                  # Setup verification script
├── QUICKSTART.md                  # This file
├── deep-reinforcement-learning/   # Cloned Udacity repo (can be removed after setup)
└── (After training)
    ├── checkpoint_actor.pth       # Trained actor weights
    ├── checkpoint_critic.pth      # Trained critic weights
    └── training_scores.png        # Training progress plot
```

## Clean Up (Optional)

After setup, you can remove the cloned repository to save space:

```bash
rm -rf deep-reinforcement-learning
```

## Resources

- **Jupyter Notebook**: http://localhost:8888 (default)
- **Project Requirements**: See README.md
- **Algorithm Details**: See Report.md
- **Unity ML-Agents**: https://github.com/Unity-Technologies/ml-agents

---

**Ready to train!** 🎾🤖

Good luck with your training! The implementation is complete and ready to go.

