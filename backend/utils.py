import pandas as pd


def get_random_sample(
    filtered_behaviour_data,
    num_rows=30
):
    """
    Randomly sample a fixed number of rows from
    the filtered behaviour DataFrame.

    Args:
        filtered_behaviour_data (pd.DataFrame):
            DataFrame containing filtered user behaviour data.

        num_rows (int):
            Number of rows to sample.

    Returns:
        pd.DataFrame:
            Randomly sampled rows.
    """

    # Check that the requested sample size is valid
    if num_rows > len(filtered_behaviour_data):
        raise ValueError(
            "The number of rows to sample exceeds "
            "the size of the DataFrame."
        )

    if num_rows < 0:
        raise ValueError(
            "The number of rows cannot be negative."
        )

    # Random sampling with a fixed seed
    sampled_data = filtered_behaviour_data.sample(
        n=num_rows,
        random_state=42
    )

    return sampled_data