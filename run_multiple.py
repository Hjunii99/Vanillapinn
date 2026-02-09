import argparse
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description="Run multiple training sessions with sequential IDs.")
    parser.add_argument("--start_id", type=int, required=True, help="Starting ID")
    parser.add_argument("--end_id", type=int, required=True, help="Ending ID (inclusive)")
    
    # Parse known args to separate start/end_id from the rest that will be passed to main.py
    args, remaining_args = parser.parse_known_args()
    
    print(f"Starting sequential training from ID {args.start_id} to {args.end_id}")
    print(f"Additional arguments passed to main.py: {remaining_args}")
    
    for current_id in range(args.start_id, args.end_id + 1):
        print(f"\n{'='*40}")
        print(f"Running training for ID: {current_id}")
        print(f"{'='*40}\n")
        
        # Construct the command
        cmd = [sys.executable, "main.py"] + remaining_args + ["-id", str(current_id)]
        
        try:
            # Run the command
            subprocess.check_call(cmd)
            print(f"\nSuccessfully completed ID {current_id}")
        except subprocess.CalledProcessError as e:
            print(f"\nError occurred while running ID {current_id}. Exiting.")
            sys.exit(1)
        except KeyboardInterrupt:
            print("\nInterrupted by user. Exiting.")
            sys.exit(0)

    print("\nAll training sessions completed successfully.")

if __name__ == "__main__":
    main()
