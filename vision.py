# Create Class Vision with outputs method
# prediction error, then trial and error to reconcile prediction error
# General intelligence could emerge from a system that continuously constructs, tests, revises and reuses internal models of the world while autonomously selecting what to learn and how to act.


"""
Learning Mechanisms

next_state = f(previous_state, current_state, future_state, alignment(action))
priors = see below
predict error = model values(predicted) - real world values(actual) which then gets stored as a value between -1, 0, 1 negative means underestimate, 0 means neutral, positive means overestimate

A simple learning-progress score: average error from N steps ago minus average error over the latest N steps. Positive means it's learning, and near zero means noise or already learned. Start there. it would be in reward and punishment

actions = importance + goal_relevance * curiosity/prediction error + novelty + priors + reliable physical tools - friction(low knowledge, no or unreliable physical tools, energy cost, priors, simulated failed state(what if it fails))

everything in the action formula is given a point between 0 and 1 depending on their relationship to any of the states
the action formula is basically reward - punishment where if the value is -1 punishment, 0 neutral, and 1 reward, alignment would act as the ultimate filter of if an action is taken at all which i think is this P(Y | do(X)) function used but with rules that it musn't break

attention is from self, related previous, current or future state


Compositional intelligence:
z = f(a,b,r)


Where:
- a = first concept(node and or edge).
- b = second concept(node and or edge).
- r = relationship between them(node and or edge).
- z = the newly composed representation(node and or edge).


P(Y | do(X))

Read this as: the probability of Y when we deliberately set X to a particular value.

Bayes' theorem(couldn't find a use for this so don't add it unless absoultely necessary):
P(H|E)= P(E|H)P(H)/P(E)

• P(...). Stands for Probability—a number between 0 and 1 (or 0% to 100%) representing how likely something is to happen.
• H. Stands for Hypothesis—the theory, cause, or event you are trying to test (e.g., "I have a cold").
• E. Stands for Evidence—the new data, clue, or observation you just received (e.g., "I am sneezing").
• |. A vertical bar meaning "given that". Whatever comes after the bar is the condition you already know to be true.

In plain English:

New confidence in a hypothesis = how well the evidence supports it × how plausible the hypothesis was beforehand, adjusted for how likely the evidence was generally.

Full Intelligence theory:
next_state = f(previous_state, current_state, future_state, action)

def f(previous_state, current_state, future_state, alignment(action)):
    walking through past nodes and edges(these 2 make up the previous state) starting from itself and using edges to find any relationships to current state or future state based on goal/task assigned or even just regular predictions on low level values like color, edges, amplitude, frequency etc(you can see why i used goal as some could be internally generated) use P(Y | do(z = f(a,b,r))) to generate potential solutions apply to every node(self, agents, entity), edge(relationships) and as stated above as action values get filled depending on it's value of -1, 0, 1 and alignement it takes an action

the action parameter is either assigned by user or internally generated
update mechanism predicted representation is compared to actual only errors get sent back to formula after being clipped to -1, 0 or 1 more representations are made or actions taken that try to reconcile the error

Prior:
A prior is an expectation or assumption that exists before evaluating some particular new evidence.

For example:
Prior	Example
Objectness	An object generally continues existing when temporarily hidden.
Continuity	Objects generally move continuously rather than teleporting.
Solidity	Two solid objects generally cannot occupy the same physical space.
Agency	Some entities can independently initiate actions.
Causality	Events can produce changes in other events.
Persistence	Many properties remain relatively stable over time.

You should also allow learned priors.

For example, after repeatedly encountering dogs, an agent might develop expectations about their movement, appearance and behaviour.

But I'd separate these into three categories:
- Built-in priors: Initial assumptions supplied by the architecture.
- Learned priors: Expectations developed through experience.
- Contextual priors: Expectations relevant to the current situation.
Why?

Because the system needs to know whether an assumption came from its original design, accumulated experience or a temporary situation.

Otherwise, a learned misconception could become indistinguishable from a fundamental assumption.

I would also give every prior a confidence value and allow it to be challenged by evidence, except for genuinely protected architectural constraints.

# TRY TO FIGURE OUT A PRIOR FOR EVERY VALUE COMING IN AS IT COULD REALLY HELP

Attention:

For every candidate node or edge, attention could consider:

Attention(x)= w_gG(x) + w_pP(x) + w_eE(x) + w_cC(x) + w_uU(x)


Where:
- G: Relevance to current goals.
- P: Relevance to the current prediction.
- E: Prediction error associated with the information.
- C: Connection to the current context and self.
- U: Uncertainty or expected usefulness of investigating it.
This gives you a mechanism for selecting which parts of the graph deserve computational resources.

Alignment:
The expression "G(a, S_t) in {0,1}" means that the function G, when applied to arguments 'a' and 'S_t', will output either 0 or 1. In simpler terms, G is a function that produces a binary result (true/false, on/off, success/failure, etc.).
"""

"""
Idea: 
NOTE: Alignment is the ultimate gate of if an action is taken or not, most dominant signal determines attention the formula below would be applied to/be the foundation of every node and edge
next_state = f(graph, action):
    P(Y | do(z = f(a,b,r)))
    
next_state = final representation(i say that but it's always open to change)
graph = previous and current representations
action = either given action or internally generated
P = Probability of whether a representation is true or an action yielded a prefered representation
Y = expected outcome/representation(since you know all info in the system is a representation)
do = proposed action
P(Y | do(z = f(a,b,r))) = a = node, b = edge(they can be hundreds of thousands of a and b) r = signal now this is where it get's a bit interesting cause i am adding priors(starting assumptions) and "emotional" signals also NOTE i would no longer use my acttion formula but would rather use friston's free energy principle where the system produce "emotional" signals and the system would then act based on those signals whichever signal wins out is the one that get's acted on when the signal "fires"
z = representation along with a signal that determines if the do part even fires, example let's say the system sees/lower level sent up half of a cat behind a couch cushion it's prior is that they should be a whole cat which is why it sent down they get compared predicted - actual then only the errors get sent back up as a prediction error the representation of a, b gets made either way then r and do determine if it gets updated(use sensor to confirm whole cat) or continue on making more a, b's and as the system can, r makes do more likely as when r value is passed a, b start generating represntations based on it(which do get made but the system should have a rule imagined is only imagined evidence only confirm it) NOTE if r doesn't make do act then Y or P don't "act" per se P hands the representation(that is Y btw) to the rest of the graph with an uncertainty gotten from the prediction error(TBD on how that would work, i think high uncertainty could mean low evidence and is just the prediction error value verbatim, or the probability of the representation being True useful for the imagined we were just talking about) on the representation as a whole to the graph, now i want to try another example just to be sure on how this would work User assigns an action which is the highest order precedence to the system so r starts firing goal relevance signals, a and b start generating representations do acts on them (Y becomes the expected representation) something like make me a coffee it then goes to the kitchen sees that the cup is gone(maybe i add rewards for accomplishing part of user task/being aligned in there not sure yet) Y the expected get's passed down and errors come back up a, b(previous) still exists but now also now has a relationship to the new nodes and edges that are forming and that could cause it to update cause since the prediction errors are still active in both old and new representation their a and b's get to work it can then model an agent moved it at a specific time(event) it then goes to resolve it if successful the relationships alter each other to affect it as the P of a successful representation already is part of the main graph it's used to minimize the P of a similar highly related(casual relationship and or similar prediction error) representaion i think this could help with abstraction and prevents trying to solve a problem you just solved, anyway once it's done retrieving the cup it starts to it's r switches back to goal_relevance or perform goal(no finalised name but here me out) since a, and b get created regardless of if they are true or not they just have a massive uncertainty label attached to them but in, my pattern matching prior rule gets applied where it starts from it's immediate P(Y | do(z = f(a,b,r))) for answers it the 'searches'(i say searches cause they are probably also active sending their P to minimize the uncertainty of highly related ones) it's immediate highely related representations(similar nodes and edges to itself, similar relationships, similar events, agents etc) which is one of the things a, b were most likely going to use in making representations anyway for it's do() let's say it proposes boil water expected outcome pops up that future action would follow P throws in it's probability, it's most likely true (this representation already exists in the graph btw what started it all was observe, predict, act, update i just never said they all always act in order they all act in different, similar or simutaeneous time) which feeds in that action into it's new/next state allowing it to generate a chain of actions continuing until it's tasks are completed so what do you think, i think this is a handful and needs to be compressed into it's core idea after review as i just used these examples to explain my point and now have so many ideas lost in the sauce

also priors and signals to start with need to be determined i propose

Signals(i just felt like certain signals could help point to their sources i know the human body doesn't always do that cause of fear and excitement but you know it could help, also high signals or incredibly low signals would determine if the system acts on it e.g. high prediction error act on it negative prediction error act on it neutral or near zero e.g. 0.123 or something like that and stay neutral and just drop the representation, also i think representations should also be able to influence signals e.g. a harmful or unaligned action is proposed by a, b with Y being the expected outcome i expect this to cause an "emotion" kenotic love for the user causing the action to get vetoed what i am saying is i think emotion should be able to bias representations being produced and representations bias emotions does my idea allow for that what do you think):
prediction error
goal
goal relevance
sensor stability(damage, reliability)
social signals(example sensor detects certain emotions on user act on it)


Priors:
Prior	Example
Objectness	An object generally continues existing when temporarily hidden.
Continuity	Objects generally move continuously rather than teleporting.
Solidity	Two solid objects generally cannot occupy the same physical space.
Agency	Some entities can independently initiate actions.
Causality	Events can produce changes in other events.
Persistence	Many properties remain relatively stable over time.
"""
