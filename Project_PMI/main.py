import argparse

from src.recognition_2d.recognize_2d import run_2d_recognition
from src.recognition_3d.recognize_3d import run_3d_recognition


def main():

    parser = argparse.ArgumentParser(
        description="2D-3D CAD Feature Recognition"
    )

    parser.add_argument(
        "--mode",
        choices=["2d", "3d", "both"],
        required=True
    )

    parser.add_argument("--drawing")
    parser.add_argument("--step")

    args = parser.parse_args()

    if args.mode in ["2d", "both"]:

        if not args.drawing:
            parser.error("--drawing is required for 2D recognition")

        print("\nStarting 2D recognition...")

        run_2d_recognition(args.drawing)

    if args.mode in ["3d", "both"]:

        if not args.step:
            parser.error("--step is required for 3D recognition")

        print("\nStarting 3D recognition...")

        run_3d_recognition(args.step)


if __name__ == "__main__":
    main()