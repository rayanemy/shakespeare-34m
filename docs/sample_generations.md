# Sample Generations

Every sample below comes from the final model (`checkpoints/early_modern_best.pt`), with the same settings:
top-k sampling, k = 40, temperature 0.8, seed 42, 120 new tokens. To reproduce one:

```bash
python generate.py --model checkpoints/early_modern_best.pt --prompt $'PROSPERO:\n' --max_tokens 120
```

## Final model (34M parameters)

### Prospero

Prospero is from *The Tempest*, a play the model never saw.

```text
PROSPERO:
I am very sorry, sir, when I take my leave of you.

LEONTES:
I pray you, sir, do you think there is no remedy.

LEONTES:
I am very sorry to be sorry for you.

LEONTES:
I'll help you to the grave.

LEONTES:
I'll help you to the grave; but if it be so,
I may be glad to see you.

LEONTES:
I do beseech you, sir,
How I have found you in the
```

### Petruchio

Petruchio is from *The Taming of the Shrew*, of which the model only saw the opening scenes.

```text
PETRUCHIO:
I am your servant.

ROMEO:
I am for you too.

PETRUCHIO:
You are my master.

ROMEO:
Well, he is yours.

PETRUCHIO:
I am for you.

ROMEO:
Your master is mine.

PETRUCHIO:
You are mine.

ROMEO:
I am yours. 'Tis mine.

PETRUCHIO:
Then am I yours.

ROMEO:
Why, then am I
```

### Lady Macbeth

```text
LADY MACBETH:
Thou art asham'd to say my wife is dead,
'Tis now a death to make a dead man weep:
And then, my gracious lord, bethink me then
What's next within thee.

[_Giving the letter._]

QUEEN MARGARET:
My wife is dead, my lord, and I am dead.

[_Exit._]

Enter Queen.

QUEEN MARGARET:
So, madam, with more care and trouble,
You may do something.

QUEEN MARGARET:
My wife is dead,
```

### Hamlet, off script

A prompt no play contains.

```text
HAMLET:
To code, or not to code.

CAMPEIUS:
My lord, to say he is my lord.

KING RICHARD II:
Why, that's my business; I was told to be so.

CAMPEIUS:
Then you must be told to be so.

KING RICHARD II:
Why, then you must be told to be so.

CAMPEIUS:
O, you must be taught to be so.
How would you have to go?

KING RICHARD III:
What would you have to do?

CAMPEIUS:
Why
```

## Original models, for comparison

The three models of the first version, trained on TinyShakespeare only (see the [README](../README.md#results)).

### Small

Prompt:

```text
To be or not to
```

Sample:

```text
To be or not to me so, the did
To peak. The countent to scarils of the comos.

LADY CAPULET:
This portune doth well shall pease to
In t
```

### Medium

Prompt:

```text
My lord,
```

Sample:

```text
My lord, I am, but I be bea tter
To see my lord, and you.

LADY ANNE:
Pray you be, and you hear you say,
But you have been to the dember of my brother:
But I am me your brother
A sis no for your heart your lord,
And be a
```

### Large

Prompt:

```text
If music be the food of love,
```

Sample:

```text
If music be the food of love,
And the cent of s of that the of to the he of aulincloud
And bow wally's found in his the de the with and se
For the to barchurgether of indeed
That promis the the frowning departsalong the the wall the furs the s s
```
