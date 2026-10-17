# Week 12 - Clustering 

This is assignment for week 12 on Clustering

## Tasks

A) Open the folder `src/` and complete the functions:

I) implement k means clustering in kmeans.py
II) complete k medoids clustering in kmedoids.py
III) implement density based scanning in dbscan.py

B) Testing your code

In the main folder, run unit tests using the following command, 
and verify that all the tests pass.
```bash 
python -m unittest discover
```

To run specific tests, run the following
```bash 
python -m unittest tests/test_public_kmeans.py
```

C) Linting

1. Style check your code with flake8 and pylint
```bash 
flake8 src/
```
Run flake8 and update the code to remove the warnings.
Rerun flake8 to ensure there are no warnings

```bash 
pylint src/
```

Run pylint to assess code quality. Make required changes
Rerun pylint to ensure that quality score is high

2. Update your code style with black, to fix style errors
```bash 
black src/
```
Use black as the final formatting tool, after running flake8 and pylint.

D) Submission

After completion of your code, commit it to your repository. Ensure frequent, incremental submissions.
Close the github issue to complete submission. Ensure that this is done, to confirm the final version of your code. 

Do **not** modify test files or any other files, except the ones in src/.

## Dependencies

Install dependencies:

``` bash
pip install -r requirements.txt
```
