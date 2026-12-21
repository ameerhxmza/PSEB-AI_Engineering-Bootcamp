import random

numbers = [50,75, 88,81, 90, 95, 100]

secret_number = random.choice(numbers)

while True:
    guess = int(input("Guess a number from 50 to 100: "))

    for number in numbers:
        if guess == secret_number:
            print("You guessed it!")
            break
        elif guess < secret_number:
            print("Too low, try again.")
            break
        elif guess > secret_number:
            print("Too high, try again.")
            break