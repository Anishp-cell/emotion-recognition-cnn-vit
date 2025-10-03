import torch
import json

def print_config_from_checkpoint(filepath):
          """Loads a PyTorch checkpoint and prints the saved configuration."""
          try:
              # Load the checkpoint. It's safest to load onto CPU.
              checkpoint = torch.load(filepath, map_location=torch.device('cpu'))

              if 'config' in checkpoint:
                  print("\\n--- Configuration from checkpoint ---")
                  config_dict = checkpoint['config']
                  # Print as a formatted JSON for readability
                  print(json.dumps(config_dict, indent=4))
                  print("\\n------------------------------------")
              else:
                  print("Error: The key 'config' was not found in the checkpoint file.")

          except FileNotFoundError:
              print(f"Error: The file '{filepath}' was not found. Please check the path.")
          except Exception as e:
              print(f"An error occurred while reading the file: {e}")
  # --- 1. EDIT THE PATH BELOW ---
      # Replace "path/to/your/best_model.pt" with the actual path to your file.
checkpoint_path = r"D:\python\A.S.T.R.A\video_recognizer\kdef_best.pt"
print_config_from_checkpoint(checkpoint_path)