# Summary
> Final Report : [Studying Degradation in Graph HyperNetworks](https://drive.google.com/file/d/10jfKO9ls6Bn8A-ELZ9hs_JuFY1Chceb6/view?usp=sharing)

This is just some helper code that can make graph generation more convenient.
The prerequisite is the GHN output file cleaned for parsing. 
Ideal format but you can tweak the parseOutput() function to accommodate your log format-

```
4/80: CONVNEXT_SMALL with 49.46M parameters...done in 0.34 sec, total param norm=159.04
Running evaluation for convnext_small...
testing: top1=10.220, top5=51.520 (10000 eval samples, time=5.52 seconds)
````

The cleaning of logs was being done using GenAI or manually. Adding a function might make it more consistent/convinient.
General work flow for creating graphs is to parse the clean output into a JSON. For example for one Neural network family the json structure would look like -
![img.png](img.png)

Then the JSON can be used to generate graphs. The code has functions to generate graphs for a single neural network family or multiple families.
