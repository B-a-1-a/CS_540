# Polynomial Regression on Lake Mendota Ice

At this site, the Wisconsin State Climatology Office keeps a record of the number of days each year that
Lake Mendota was covered by ice. We provide you with a cleaned version of the dataset, which starts from
the year 1855-56 and ends in year 2022-23. In this assignment, you will run a polynomial regression on the
dataset and use your model to predict the number of ice days in future years. The dataset ice_data.csv will
contain two columns:

- the starting year, x
  - For 1855-56, x = 1855
  - For 2008-09, x = 2008
- the number of ice days in that year, y
  - For 1855-56, y = 118
  - For 2008-09, y = 97

We also provide you with an example dataset toy.csv with fake numbers to assist you with testing.

## Input Details

For the followed questions, you need to write a python program `hw5.py`. Your code should take four arguments
(we will explain them below):

1. the name of the csv file to read (e.g. ice_data.csv)
2. the polynomial degree (e.g. 2)
3. the learning rate for gradient descent (e.g. 0.01)
4. the number of iterations to run gradient descent for (e.g. 100)

In particular, we will run your code as follows:

`$ python3 hw5.py filename.csv degree learning_rate iterations`

As a reminder, to get the arguments you can use the following code:
```python
import sys
filename = sys.argv[1]
degree = int(sys.argv[2])
learning_rate = float(sys.argv[3])
iterations = int(sys.argv[4])
```

Your `hw5.py` will need to produce figures for Questions 1 and 4e, and print answers for Questions 2, 3, 4a-d,
5, and 6. An example output for the printed statements is provided at the end of this writeup.

## Question 1: Data Visualization

Plot the number of frozen days versus the year from the dataset in the inputted `filename.csv`. **Save the plot as data_plot.jpg exactly. Do not call `plt.show()`.** You can save the plot by using the following code:

```python
plt.savefig("data_plot.jpg")
```

For reference, here is the expected output `data_plot.jpg` for `toy.csv`:

![Expected output data_plot.jpg for toy.csv](image)

Note: You do not need to exactly match the plot style, but you should have an x-axis label and y-axis label.

**Summary**: Plot year vs. number of frozen days and save it to "data_plot.jpg" using `plt.savefig`.
