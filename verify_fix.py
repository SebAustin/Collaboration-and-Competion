#!/usr/bin/env python3
"""
Verification script to check if Soccer.ipynb has been fixed
"""
import json

notebook_path = "Soccer.ipynb"

print("=" * 70)
print("VERIFICATION: Checking Soccer.ipynb on disk")
print("=" * 70)

with open(notebook_path, 'r', encoding='utf-8') as f:
    notebook = json.load(f)

# Find the train_soccer function cell
found_cell = False
has_old_lr = False
has_new_actor_lr = False
has_new_critic_lr = False
cell_number = None

for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        
        if 'def train_soccer' in source:
            found_cell = True
            cell_number = i
            
            # Check for old parameter
            if 'lr=3e-4' in source:
                has_old_lr = True
            
            # Check for new parameters
            if 'actor_lr=3e-4' in source:
                has_new_actor_lr = True
            if 'critic_lr=1e-3' in source:
                has_new_critic_lr = True
            
            print(f"\n✓ Found train_soccer function in cell {i}")
            print(f"\nParameter Check:")
            print(f"  Old 'lr=3e-4' present:        {has_old_lr}")
            print(f"  New 'actor_lr=3e-4' present:  {has_new_actor_lr}")
            print(f"  New 'critic_lr=1e-3' present: {has_new_critic_lr}")
            
            # Print relevant section
            lines = source.split('\n')
            print(f"\nMAPPOAgent creation code (lines with lr):")
            for j, line in enumerate(lines, 1):
                if 'lr' in line.lower() and 'MAPPOAgent' not in line:
                    print(f"  {j:3d}: {line}")
            
            break

print("\n" + "=" * 70)
if not found_cell:
    print("✗ ERROR: Could not find train_soccer function")
elif has_old_lr:
    print("✗ FAILED: File still contains old 'lr=3e-4' parameter")
    print("\n  The fix script may not have worked properly.")
    print("  You need to manually edit Cell 11 in Jupyter.")
elif has_new_actor_lr and has_new_critic_lr:
    print("✓ SUCCESS: File has been properly fixed on disk!")
    print("\n  Next steps:")
    print("  1. Restart Jupyter kernel (Kernel → Restart)")
    print("  2. Re-run Cell 1 (imports)")
    print("  3. Re-run Cell 11 (train_soccer)")
    print("  4. Run Cell 13 (training)")
else:
    print("✗ UNEXPECTED: File is missing expected parameters")
print("=" * 70)

