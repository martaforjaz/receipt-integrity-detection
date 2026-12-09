"""Select the next unused CORU cohort for the two paired comparisons."""
from coru_fields import main

if __name__ == "__main__":
    main(split="train",fresh=True,paired_holdout=True)
