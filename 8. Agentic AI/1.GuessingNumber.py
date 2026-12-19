import random

numbers = [50,75, 88,81, 90, 95, 100]

secret_number = random.choice(numbers)

while True:
    guess = int(input("Guess a number from 50 to 100: "))

    if guess == secret_number:
        print("Congratulations! You guessed correctly.")
        break

    elif guess < secret_number:
        print("Too low! Try again.")

    else:
        print("Too high! Try again.")