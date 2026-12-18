# Generative Adversarial Networks

## 📌 Lecture Overview

A Generative Adversarial Network (GAN) is an implicit generative model that learns to produce new samples by approximating the probability distribution of real data without explicitly calculating its probability density.

The central objective of generative learning is:

```math
p_g(x)\approx p_{\mathrm{data}}(x)
```

GANs achieve this objective through competition between two neural networks: a **Generator**, which produces synthetic samples, and a **Discriminator**, which distinguishes generated samples from real data.

### From Random Inputs to Adversarial Learning

The Generator transforms latent vectors sampled from a simple probability distribution into structured data:

```math
z\sim p_z(z),\qquad \tilde{x}=G(z;\theta_g)
```

Unlike supervised learning, GAN training does not require a target output for each latent vector. Instead, the Discriminator provides a learned training signal that guides the Generator toward producing realistic samples.

The competition between these networks is formulated as a minimax optimization problem:

```math
\min_{\theta_g}\max_{\theta_d}V(G,D)
```

where

```math
V(G,D)=\mathbb{E}_{x\sim p_{\mathrm{data}}}[\log D(x)]+\mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]
```

Under ideal optimization conditions, this objective connects adversarial learning to the minimization of Jensen-Shannon Divergence:

```math
V(G,D^*)=-\log 4+2D_{\mathrm{JS}}(p_{\mathrm{data}}\parallel p_g)
```

The theoretical equilibrium is reached when the generated distribution matches the real distribution:

```math
p_g=p_{\mathrm{data}},\qquad D^*(x)=\frac{1}{2}
```

However, a Discriminator output near $0.5$ alone does not establish that this equilibrium has been reached.

### From Theoretical Objectives to Practical Training

GAN training generally uses alternating optimization, updating one network while holding the parameters of the other fixed. During Generator updates, gradients propagate through the Discriminator to provide information about how generated samples should change.

The original minimax objective can produce weak gradients when the Discriminator easily identifies generated samples. The non-saturating Generator loss addresses this particular limitation:

```math
L_G^{\mathrm{NS}}=-\mathbb{E}_{z\sim p_z}[\log D(G(z))]
```

Effective training therefore depends not only on the theoretical objective but also on gradient behavior, learning rates, update frequencies, and the balance between the two networks.

### Evaluating Generation and Diagnosing Instability

Adversarial training losses alone cannot reliably measure generative performance because the Discriminator continually changes during training.

Generation must instead be evaluated from two complementary perspectives:

- **Fidelity:** How closely individual generated samples resemble real data.
- **Diversity:** How extensively generated samples represent the variations present in the real distribution.

Inception Score (IS), Fréchet Inception Distance (FID), and generative Precision and Recall provide complementary evaluation perspectives. High fidelity combined with low diversity can indicate **Mode Collapse**, where the Generator concentrates probability on only a limited portion of the real distribution.

Stabilization techniques address different causes of adversarial training failure. Unrolled GAN considers the anticipated response of the Discriminator, while Wasserstein GAN changes how distribution differences are measured. Gradient constraints, balanced optimization, and information about sample collections provide additional approaches to improving training behavior.

### Extending GANs Beyond Unconditional Generation

Once the foundations of adversarial learning and stabilization are understood, GAN architectures can be extended to support more specific generation tasks.

- **VAE-GAN** combines latent representation learning with adversarial evaluation.
- **Conditional GAN** introduces conditioning information to control generated categories or attributes.
- **Image-to-Image Translation** learns transformations between image domains, including situations where paired training samples are unavailable.
- **Progressive GAN (ProGAN)** gradually increases image resolution to support high-resolution synthesis.
- **Neural Style Transfer** separates image content from style through learned feature representations and statistics.
- **StyleGAN** introduces intermediate latent representations and layer-specific style control, allowing different spatial scales of generated features to be adjusted.

These extensions demonstrate how generation objectives, latent representations, spatial structure, and architectural design can work together to improve controllability.

StyleGAN also illustrates the connection between generation control and the quality–diversity trade-off: restricting latent representations toward their average can improve the quality of typical samples while reducing the occurrence of rare features.

### GANs in the Broader Generative Modeling Landscape

Autoregressive models represent distributions through sequential conditional probabilities, VAEs construct probabilistic latent-variable models, and diffusion models generally generate samples through iterative denoising.

GANs distinguish themselves by learning a direct sample-generation function through adversarial feedback. After training, the Generator can typically produce new samples through a single forward pass.

This makes GANs useful for efficient sample generation, while training instability, distribution coverage, and controllability remain important design considerations. Model selection ultimately depends on the required generation capabilities, representation structure, evaluation results, and computational costs.

---

## 📖 Full Article

- English  
  https://zeromathai.com/en/generative-adversarial-networks-course-en/
- Korean  
  https://zeromathai.com/generative-adversarial-networks-course/

👉 Other languages are available on the website

---

## 📚 Table of Contents

1. [Gan Fundamentals Generator Discriminator](#section-1)
2. [Gan Adversarial Objective Minimax Nash Equilibrium](#section-2)
3. [Gan Training Algorithms And Optimization](#section-3)
4. [Generative Model Quality Diversity And Evaluation](#section-4)
5. [Gan Training Instability And Stabilization](#section-5)
6. [Gan Variants Conditional Image Generation And Translation](#section-6)
7. [High Resolution Image Generation And Style Control](#section-7)

---

<a id="section-1"></a>
## 1. Gan Fundamentals Generator Discriminator

### GAN Fundamentals: Generator and Discriminator

A Generative Adversarial Network (GAN) is a generative model that transforms random inputs into new samples resembling real data. Its architecture consists of two neural networks with complementary but competing objectives:

- **Generator:** Produces new data samples from random latent vectors.
- **Discriminator:** Learns to distinguish generated samples from real training samples.

The fundamental principle of GANs is that the Generator improves its ability to generate realistic data using feedback from the Discriminator, while the Discriminator continuously improves its ability to identify generated data.

### Generative Learning and Data Distributions

Unlike a classification model, which determines the category of an existing input, a generative model learns the characteristics and underlying structure of training data to produce new samples. Its objective is not to reproduce individual training examples but to capture the relationships, combinations, and frequencies of features found in real data.

Consider a $256\times256$ RGB facial image. Each pixel contains three color components, resulting in 196,608 numerical values. Independently sampling these values from a uniform distribution would typically produce meaningless visual noise.

Generating a realistic face requires learning relationships among numerous features:

- The relative positions of the eyes, nose, and mouth.
- Color and brightness relationships between neighboring pixels.
- Facial shapes and expressions.
- Structural dependencies among different facial features.

These relationships are collectively represented by the probability distribution of real data.

Let $p_{\mathrm{data}}(x)$ denote the real data distribution and $p_g(x)$ denote the distribution of samples produced by the Generator. The fundamental learning objective of a GAN is:

```math
p_g(x)\approx p_{\mathrm{data}}(x)
```

Here, $x$ represents an individual data sample, such as an image or an audio recording.

When the generated distribution closely approximates the real distribution, individual generated samples exhibit realistic structures, while collections of generated samples reflect the diversity, combinations, and frequencies of features observed in real data.

However, explicitly representing and evaluating a high-dimensional probability distribution with complex dependencies among hundreds of thousands of components is difficult. Different generative modeling approaches address this difficulty in different ways.

### Likelihood-Based Models and Implicit Generative Models

#### Likelihood-Based Generative Modeling

One approach to generative learning is to evaluate how much probability or probability density a model assigns to observed training data.

For discrete data, the model assigns probabilities to individual outcomes. For continuous data, it assigns probability densities that describe how probability is concentrated around particular values.

When the observed data remains fixed and the model parameters change, the probability or probability density assigned to the observations also changes. Expressing this quantity as a function of the model parameters gives the **likelihood**.

Probability describes possible observations under a given model, whereas likelihood evaluates how well different model parameters explain fixed observations.

Generative models that learn through likelihood or likelihood-related objectives are called **Likelihood-Based Models**. Representative examples include Autoregressive Models, Variational Autoencoders (VAEs), and Flow-Based Models.

#### Autoregressive Models

An Autoregressive Model represents a high-dimensional data distribution as a product of sequential conditional distributions:

```math
p(x)=\prod_{i=1}^{n}p(x_i\mid x_1,\ldots,x_{i-1})
```

where:

- $n$ is the total number of data components.
- $x_i$ is the $i$-th component.
- $p(x_i\mid x_1,\ldots,x_{i-1})$ represents the conditional distribution of the current component given the preceding components.

Rather than modeling all components simultaneously, the model decomposes the joint distribution into conditional distributions. If each conditional term can be evaluated, the likelihood of the complete observation can also be evaluated.

#### Variational Autoencoders

A Variational Autoencoder introduces a latent variable $z$ that is not directly observed in the data. The observed data is modeled as being generated probabilistically from this latent variable.

Because an observation can arise from multiple possible latent variable values, its marginal distribution is obtained by integrating over the latent distribution:

```math
p(x)=\int p(z)p(x\mid z)\,dz
```

Here, $p(z)$ is the prior distribution of the latent variable, and $p(x\mid z)$ is the conditional distribution of the observed data given that variable.

In typical VAEs, evaluating this integral exactly is difficult because of the dimensionality of the latent variable and the complexity of the generation process.

Instead of directly evaluating the log-likelihood, a VAE maximizes a tractable lower bound known as the **Evidence Lower Bound (ELBO)**.

#### GANs as Implicit Generative Models

If the primary objective is to generate new samples, explicitly evaluating the likelihood of each observation is not necessarily required.

An **Implicit Generative Model** defines its generated distribution indirectly through a sample-generation mechanism rather than through an explicitly evaluable probability density function.

GANs are representative implicit generative models. They learn a generation process by comparing real and generated samples without directly evaluating the likelihood of individual observations.

| Model | Distribution representation | Learning approach |
|---|---|---|
| Autoregressive Model | Product of conditional distributions | Likelihood-based learning |
| Variational Autoencoder | Marginal distribution over latent variables | Maximization of the ELBO |
| GAN | Distribution induced by a learned transformation | Adversarial comparison of real and generated samples |

This distinction explains why GANs introduce a Discriminator: it provides a learning criterion without requiring explicit evaluation of the generated probability density.

### Transforming Random Inputs into Realistic Data

Although real training samples are available, the complete probability distribution from which they originate is generally unknown. Consequently, directly drawing new samples from that distribution is difficult.

GANs instead begin with a simple probability distribution from which samples can easily be drawn, such as a normal or uniform distribution.

The distribution used to produce random inputs is called the **Latent Noise Distribution**, and a vector sampled from this distribution is called a **Latent Vector**.

The generation process is expressed as:

```math
z\sim p_z(z)
```

```math
\tilde{x}=G(z;\theta_g)
```

where:

- $p_z(z)$ is the predefined latent noise distribution.
- $z$ is a sampled latent vector.
- $G$ is the transformation function implemented by the Generator.
- $\theta_g$ represents the trainable parameters of the Generator.
- $\tilde{x}$ is a generated data sample.

The overall generation mechanism can be summarized as:

```text
Latent Noise Distribution
|
v
Random Latent Vector
|
v
Generator
|
v
Generated Data Sample
```

For example, a GAN designed to generate $256\times256$ RGB facial images may transform a latent vector containing 128 values sampled from a normal distribution into an image containing 196,608 numerical components.

This transformation involves more than increasing the number of numerical values. Through learned weights and nonlinear operations across multiple neural network layers, the Generator establishes structural relationships among output components.

The latent vector does not need to explicitly specify the positions of the eyes or the color of the skin. The Generator learns transformations capable of producing images with these characteristics.

Repeatedly sampling latent vectors and applying the Generator produces a collection of outputs whose probability distribution is $p_g(x)$.

Changing the Generator parameters $\theta_g$ changes the mapping from latent vectors to generated samples and can therefore change the entire generated distribution.

#### Determinism and Output Diversity

For a deterministic Generator without additional random operations, a fixed latent vector produces the same output whenever the Generator parameters remain unchanged.

However, different latent vectors do not necessarily produce samples with meaningfully different characteristics.

Generated diversity depends on both:

- The probability distribution from which latent vectors are sampled.
- The transformation function learned by the Generator.

Random inputs alone do not guarantee diverse outputs. The essential learning target of a GAN is the transformation function $G$ that converts those inputs into samples resembling real data.

### The Roles of the Generator and Discriminator

#### Why the Generator Needs a Discriminator

In conventional supervised learning, each input has a corresponding target, allowing the model to calculate prediction errors by comparing its output with the expected result.

A GAN does not have a predefined correct image for each latent vector. There is no specific target image that the Generator must reproduce when given a particular random input.

Consequently, comparing a generated image against a predetermined target image is not a suitable general learning mechanism.

Although the correct output for each latent vector is unknown, the origin of each sample is known:

- Real training samples receive the label 1.
- Generated samples receive the label 0.

This creates a binary classification problem that can provide feedback to the Generator.

#### The Discriminator as a Binary Classifier

The Discriminator receives either a real sample $x$ or a generated sample $G(z)$ and estimates whether the input originates from the real training data.

In a basic GAN, its output satisfies:

```math
D(x;\theta_d)\in[0,1]
```

where $D$ is the discrimination function and $\theta_d$ represents its trainable parameters.

An output closer to 1 indicates that the Discriminator considers the input more likely to be real. An output closer to 0 indicates that it considers the input more likely to be generated.

The Discriminator's output must not be confused with the real data distribution $p_{\mathrm{data}}(x)$.

The Discriminator does not directly evaluate the probability or probability density of an observation under the real distribution. Instead, it estimates the origin of an input by learning to distinguish between real and generated samples.

This distinction allows the Discriminator to provide a useful evaluation mechanism even when the real data distribution cannot be explicitly calculated.

#### Interaction Between the Two Networks

The Generator and Discriminator form an interconnected learning system:

```text
Random Latent Vector
|
v
Generator
|
v
Generated Sample ----+
|
v
Real Training Sample -> Discriminator
|
v
Real/Fake Prediction
|
v
Learning Loss
```

The Generator determines which synthetic samples are presented to the Discriminator. The Discriminator determines the evaluation criterion used to improve the Generator.

| Property | Generator | Discriminator |
|---|---|---|
| Input | Latent vector $z$ | Real sample $x$ or generated sample $G(z)$ |
| Output | Generated sample $\tilde{x}$ | Estimated real-data classification score |
| Trainable parameters | $\theta_g$ | $\theta_d$ |
| Primary objective | Generate samples classified as real | Distinguish real samples from generated samples |
| Role during generation | Required | Generally unnecessary |

### Adversarial Learning

The Generator and Discriminator have opposing objectives regarding generated samples. This learning mechanism is called **Adversarial Learning**.

The Discriminator attempts to classify real samples as real and generated samples as generated:

```math
D(x)\rightarrow 1,\qquad D(G(z))\rightarrow 0
\quad \text{(Discriminator)}
```

The Generator attempts to produce samples that the Discriminator classifies as real:

```math
D(G(z))\rightarrow 1
\quad \text{(Generator)}
```

Here, $D(x)$ is the Discriminator's output for a real sample, while $D(G(z))$ is its output for a generated sample.

The arrows represent the intended directions of parameter optimization for each network. They do not imply that both networks simultaneously reach their desired outputs or that their predictions change monotonically throughout training.

The opposing objectives establish a competitive learning relationship. As the Generator improves, the Discriminator must learn more subtle differences between real and generated data. As the Discriminator improves, the Generator must adapt to the revised evaluation criterion.

#### Learning Through Discriminator Feedback

The Generator requires a numerical learning criterion that indicates how successfully its outputs satisfy its objective.

A loss is therefore calculated from the Discriminator's evaluation of generated samples. The Generator parameters are adjusted to reduce this loss relative to the current Discriminator.

During a Generator update, the Discriminator parameters remain fixed. Nevertheless, backpropagation through the Discriminator provides information about how changes in the Generator parameters affect the Generator loss.

The Discriminator thus serves as a learned evaluation function rather than a fixed comparison against a predefined target sample.

#### Alternating Learning Mechanism

A typical GAN improves its two networks alternately, keeping one network's parameters fixed while updating the other.

1. **Generate samples.** Draw random latent vectors and transform them into data samples using the current Generator.

2. **Update the Discriminator.** Keep the Generator parameters fixed. Compare predictions for real and generated samples against their respective labels, and adjust the Discriminator parameters to reduce its classification loss.

3. **Update the Generator.** Keep the Discriminator parameters fixed. Calculate the Generator loss from the Discriminator's predictions for generated samples. Use backpropagation to determine how the loss responds to changes in the Generator parameters, and update only those parameters.

4. **Repeat.** Produce new samples using the updated Generator and continue alternating between the two learning processes.

```text
Generate Samples
|
v
Update Discriminator
(Generator parameters fixed)
|
v
Update Generator
(Discriminator parameters fixed)
|
v
Generate New Samples
|
+---- Repeat
```

Early in training, the Generator may fail to reproduce important structural characteristics of real data, allowing the Discriminator to distinguish the two sample types relatively easily.

As the Generator improves, the Discriminator must identify increasingly subtle differences. The Generator subsequently adapts to the improved discrimination criteria.

Because changes in either network affect the learning environment of the other, GAN training can be understood through a **Game-Theoretic Approach**.

#### Limitations of Adversarial Feedback

Competition between two neural networks does not guarantee successful learning.

If the Discriminator has insufficient discrimination capability, it may fail to provide a useful evaluation criterion for the Generator.

Conversely, if the Discriminator distinguishes generated samples too easily, the Generator may receive weak learning signals, depending on the objective function being used.

This mutual dependence is a fundamental source of difficulty in GAN training. The usefulness of the Generator's learning signal depends on the current Discriminator, while the Discriminator's learning problem depends on the current Generator.

### Generation After Training

Once training is complete, the Discriminator is generally no longer required to generate new samples.

New data can be produced by sampling a latent vector and applying the trained Generator:

```math
z\sim p_z(z)
```

```math
\tilde{x}=G(z;\theta_g)
```

The Generator retains the learned transformation from the latent noise distribution to the generated data distribution.

A conventional GAN can therefore generate a complete sample using a single forward pass through the Generator.

The Discriminator is primarily a mechanism for learning the transformation rather than a necessary component of the final sample-generation process.

### GANs Compared with Diffusion Models

GANs and Diffusion Models both generate new data from random inputs, but they use fundamentally different generation mechanisms.

A GAN learns a direct transformation from a latent vector to a completed data sample.

A Diffusion Model learns to reverse a process that progressively adds noise to real data. During generation, it begins with random noise and gradually constructs the data structure through multiple denoising operations.

```text
GAN:

Random Latent Vector -> Generator -> Completed Sample


Diffusion Model:

Random Noise
|
v
Denoising Step
|
v
Denoising Step
|
v
...
|
v
Completed Sample
```

#### Generation Quality

Both approaches can generate high-quality data.

GAN architectures such as StyleGAN demonstrate the ability to produce detailed and realistic images. Diffusion Models are also effective at reproducing complex and fine-grained data structures.

Neither generation mechanism alone guarantees superior sample quality.

#### Generation Diversity

GANs can experience **Mode Collapse**, in which different latent vectors are transformed into similar outputs.

When this occurs, the generated distribution reproduces only part of the real data distribution. Individual samples may appear realistic even though the overall collection lacks sufficient diversity.

Diffusion Models are generally more resistant to this particular form of diversity loss and can be advantageous when broad coverage of the real data distribution is important.

#### Training Stability

GANs require the joint optimization of two competing neural networks. Changes in either network affect the learning conditions of the other, potentially introducing instability.

Conventional Diffusion Models learn denoising operations without requiring adversarial competition between two networks. Their training is therefore generally more stable in this respect.

#### Inference Cost

Inference is the process of executing a trained model to obtain new results.

A conventional GAN generates a sample using a single forward pass through its Generator. A conventional Diffusion Model requires multiple denoising operations, which can increase inference time and computational cost.

| Property | GAN | Diffusion Model |
|---|---|---|
| Generation mechanism | Direct latent-to-data transformation | Iterative denoising |
| Generation quality | Capable of producing detailed, realistic samples | Capable of reproducing complex, detailed structures |
| Generation diversity | Susceptible to mode collapse | Generally more resistant to this form of diversity loss |
| Training stability | Affected by adversarial competition | Generally more stable without adversarial competition |
| Inference cost | Typically a single Generator forward pass | Typically multiple denoising operations |

These differences describe general tendencies rather than universal guarantees. Actual performance depends on the neural network architecture, learning objective, and sampling algorithm.

The defining characteristic of a GAN is its ability to learn an implicit data distribution through adversarial feedback. The Generator learns how to transform easily sampled random inputs into realistic data, while the Discriminator supplies an adaptive evaluation criterion. This architecture enables direct and efficient sample generation, but its competitive learning mechanism also introduces challenges involving training stability and distribution coverage.`

---

<a id="section-2"></a>
## 2. Gan Adversarial Objective Minimax Nash Equilibrium

### Adversarial Learning as an Optimization Problem

A Generative Adversarial Network (GAN) trains a Generator and a Discriminator with opposing objectives. The Discriminator attempts to distinguish real data from generated data, while the Generator attempts to produce data that the Discriminator cannot reliably distinguish from real samples.

Consider a model trained to generate human faces. Although the training dataset contains many facial images, there is no predefined correct image corresponding to a particular random input vector. Consequently, the Generator cannot rely on a conventional supervised learning objective that directly compares its output with a known target.

Instead, the Discriminator provides the evaluation signal required to train the Generator.

Let $G$ denote the Generator with trainable parameters $\theta_g$, and let $D$ denote the Discriminator with trainable parameters $\theta_d$.

The Generator transforms a random input vector into a generated sample:

```math
\tilde{x}=G(z;\theta_g),\quad z\sim p_z(z)
```

Here:

- $z$ is a random vector sampled from an input distribution $p_z$, such as a normal distribution.
- $\tilde{x}$ represents the generated sample.
- $\theta_g$ determines how the Generator transforms its input into an output.

Repeatedly sampling random input vectors and passing them through the Generator produces a generated data distribution, denoted by $p_g$.

The ultimate objective is not to reproduce individual training samples, but to make $p_g$ approximate the real data distribution $p_{\mathrm{data}}$.

### Opposing Training Objectives

An objective function mathematically expresses how well a model achieves its training goal. In a basic GAN, the objectives of both networks are constructed from the Discriminator's predictions.

The Discriminator outputs a value between 0 and 1 representing its estimated probability that an input belongs to the real data distribution.

| Estimated probability | Real sample $x$ | Generated sample $G(z)$ |
|---|---|---|
| Input is real | $D(x)$ | $D(G(z))$ |
| Input is generated | $1-D(x)$ | $1-D(G(z))$ |

These outputs represent the Discriminator's current estimates rather than guaranteed knowledge of the origin of each sample.

#### Discriminator Objective

The Discriminator attempts to increase $D(x)$ for real samples and decrease $D(G(z))$ for generated samples.

With the Generator fixed, its training direction can be expressed intuitively as:

```math
\max_{\theta_d}\left[D(x)+1-D(G(z))\right]
```

The Discriminator adjusts its parameters to maximize the sum of the probabilities assigned to the correct classifications.

#### Generator Objective

The Generator has the opposite objective for generated samples. With the Discriminator fixed, it adjusts its parameters to increase the probability that generated samples are classified as real:

```math
\max_{\theta_g}D(G(z))
```

An equivalent expression is:

```math
\min_{\theta_g}\left[1-D(G(z))\right]
```

Increasing $D(G(z))$ necessarily decreases $1-D(G(z))$. These two expressions therefore describe the same optimization goal.

For example, suppose the Discriminator assigns a probability of 0.95 to a real facial image and 0.10 to a generated facial image.

- The Discriminator attempts to move these predictions closer to 1 and 0, respectively.
- The Generator attempts to modify its generated images so that the same Discriminator assigns them higher probabilities of being real.

The prediction $D(G(z))$ is therefore the point at which the training objectives of the two networks directly conflict.

### Expectation-Based Adversarial Objectives

The probability-based expressions above provide an intuitive description of adversarial learning. However, the original GAN objective uses logarithmic probabilities to formulate the binary classification problem.

The logarithm assigns a substantially larger penalty when the probability of a correct classification becomes very small.

For example:

- $\log(0.9)\approx-0.105$
- $\log(0.01)\approx-4.605$

The logarithmic transformation preserves the direction in which individual probabilities should change while modifying how strongly individual samples contribute to the objective function and parameter updates.

Because a generative model must learn the characteristics of an entire distribution rather than a single sample, these logarithmic probabilities are averaged over the corresponding probability distributions using expectations.

#### Discriminator Objective Function

The Discriminator's objective is defined as:

```math
J_D=
\mathbb{E}_{x\sim p_{\mathrm{data}}}[\log D(x)]
+
\mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]
```

The two terms have distinct roles:

- **Real-data term:** The expectation of the log probability that samples drawn from $p_{\mathrm{data}}$ are correctly classified as real.
- **Generated-data term:** The expectation of the log probability that samples produced from random inputs drawn from $p_z$ are correctly classified as generated.

Both terms receive equal weight. The Discriminator adjusts $\theta_d$ to maximize $J_D$.

#### Generator Objective Function

When training the Generator, the Discriminator's parameters remain fixed. Changing the Generator does not affect the Discriminator's predictions on real samples.

Consequently, only the second term of the Discriminator's objective depends on the Generator.

The original minimax Generator objective is:

```math
J_G=
\mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]
```

The Generator minimizes $J_G$ by adjusting $\theta_g$.

As $D(G(z))$ increases, both $1-D(G(z))$ and its logarithm decrease. Minimizing this objective therefore encourages the Generator to produce samples that the Discriminator is more likely to classify as real.

#### Minibatch Approximation

Computing exact expectations over entire probability distributions is generally impractical during neural network training. Instead, the objectives are approximated using randomly sampled minibatches.

Given $m$ real samples and $m$ random input vectors, the Discriminator objective becomes:

```math
J_D\approx
\frac{1}{m}\sum_{i=1}^{m}\log D(x^{(i)})
+
\frac{1}{m}\sum_{i=1}^{m}\log(1-D(G(z^{(i)})))
```

The corresponding Generator objective is approximated by:

```math
J_G\approx
\frac{1}{m}\sum_{i=1}^{m}\log(1-D(G(z^{(i)})))
```

Here, $m$ is the minibatch size, $x^{(i)}$ is the $i$-th real sample, and $z^{(i)}$ is the $i$-th random input vector.

A minibatch average may differ from the true expectation over the entire distribution. By repeatedly drawing new samples, however, the training process can stochastically approximate the distribution-level objectives.

### The Minimax Game

GAN training differs from optimizing a single neural network because the optimization conditions of each network depend on the current state of the other.

When the Generator changes, the distribution of samples that the Discriminator must classify also changes. When the Discriminator changes, the learning signal received by the Generator changes.

The original GAN combines these interacting objectives into a shared value function $V(G,D)$:

```math
V(G,D)=J_D
```

Explicitly, this value function is:

```math
V(G,D)=
\mathbb{E}_{x\sim p_{\mathrm{data}}}[\log D(x)]
+
\mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]
```

The joint optimization problem is formulated as a minimax game:

```math
\min_{\theta_g}\max_{\theta_d}V(G,D)
```

The two optimization operations have different interpretations:

- **Inner maximization:** For a fixed Generator, find the Discriminator that distinguishes real and generated samples as effectively as possible.
- **Outer minimization:** Find a Generator that makes real and generated samples difficult to distinguish, even when facing an optimally trained Discriminator.

The Generator therefore attempts to minimize the maximum value achievable by the Discriminator.

#### Alternating Optimization

In practical neural networks, finding the exact optimal Discriminator for every possible Generator update is difficult.

Instead, GAN training uses alternating optimization, repeatedly fixing one network while updating the other.

1. **Discriminator update:** Fix the Generator and update $\theta_d$ to increase $V(G,D)$ using real and generated samples.
2. **Generator update:** Fix the Discriminator and update $\theta_g$ to decrease $V(G,D)$ using the Discriminator's predictions on generated samples.
3. **Repeat:** Continue updating both networks in response to their changing states.

| Network | Fixed parameters | Updated parameters | Optimization direction |
|---|---|---|---|
| Discriminator | $\theta_g$ | $\theta_d$ | Maximize $V(G,D)$ |
| Generator | $\theta_d$ | $\theta_g$ | Minimize $V(G,D)$ |

Alternating optimization allows each network to respond to the current state of its opponent. It should not, however, be confused with an exact solution to the theoretical minimax problem.

### Nash Equilibrium

Because the Generator and Discriminator have opposing objectives, improvement in either network alone does not establish that GAN training has succeeded.

In game theory, a Nash equilibrium is a state in which no participant can obtain a better outcome by independently changing its strategy while the other participants keep their strategies fixed.

In the GAN minimax game, this means that:

- The Discriminator cannot increase $V(G,D)$ by changing only its own parameters.
- The Generator cannot decrease $V(G,D)$ by changing only its own parameters.

Understanding this equilibrium requires examining the relationship between the real and generated data distributions.

#### Optimal Discriminator for a Fixed Generator

Assume that:

- The Generator is fixed.
- The Discriminator has sufficient representational capacity and can be optimized ideally.
- The real and generated distributions have probability densities with respect to a common reference measure.
- Both distributions receive equal weight in the objective function.

Under these assumptions, the optimal Discriminator is:

```math
D^*(x)=
\frac{p_{\mathrm{data}}(x)}
{p_{\mathrm{data}}(x)+p_g(x)}
```

Here, $p_{\mathrm{data}}(x)$ and $p_g(x)$ represent the probability densities of the real and generated distributions at $x$.

The optimal prediction depends on the relative density of the two distributions:

- When the real-data density is higher, the optimal Discriminator assigns a higher probability that the sample is real.
- When the generated-data density is higher, it assigns a lower probability that the sample is real.
- When both densities are equal and positive, the optimal prediction is 0.5.

If both densities are zero, neither distribution produces samples in that region. The objective function therefore does not determine the Discriminator's output there.

For example, suppose the probability densities at a particular point are:

```math
p_{\mathrm{data}}(x)=0.08,\quad p_g(x)=0.02
```

The optimal Discriminator output is:

```math
D^*(x)=
\frac{0.08}{0.08+0.02}
=0.8
```

If the Generator increases its density at that point to 0.08, the optimal prediction becomes:

```math
D^*(x)=
\frac{0.08}{0.08+0.08}
=0.5
```

This illustrates how the Generator can reduce the Discriminator's ability to distinguish the two distributions by matching their probability densities.

However, matching the densities at a single point does not establish that the entire distributions are identical.

#### Distribution Matching at Equilibrium

If the Generator has sufficient capacity to represent the real data distribution and the Discriminator can be optimized ideally, the global optimum of the minimax problem occurs when:

```math
p_g(x)=p_{\mathrm{data}}(x)
```

In regions where the two densities are equal and positive, the optimal Discriminator becomes:

```math
D^*(x)=\frac{1}{2}
```

When the distributions coincide, the characteristics of a sample provide no basis for distinguishing whether it originated from the real or generated distribution.

In regions where both densities are zero, the Discriminator can also be assigned an output of 0.5 without affecting its objective. This allows an optimal Discriminator that outputs 0.5 throughout the entire input space.

The resulting Generator and Discriminator are mutual best responses:

- The Discriminator cannot improve its objective because the real and generated distributions are identical.
- The Generator cannot reduce the shared objective because the fixed Discriminator assigns the same probability to every possible generated sample.

This combination constitutes an ideal Nash equilibrium of the original GAN.

#### Objective Value at Equilibrium

At the ideal equilibrium, the probabilities assigned to correct classifications are both 0.5:

```math
D^*(x)=\frac{1}{2}
```

```math
1-D^*(G^*(z))=\frac{1}{2}
```

Both expectation terms in the shared objective therefore become $\log(0.5)$.

Using natural logarithms, the equilibrium value is:

```math
V(G^*,D^*)=
\log\frac{1}{2}
+
\log\frac{1}{2}
=
-\log 4
```

Here, $G^*$ and $D^*$ denote the Generator and Discriminator at the ideal equilibrium.

This value characterizes the theoretical equilibrium of the original minimax objective. It is not, by itself, a reliable certificate of successful training.

An insufficiently trained Discriminator may also produce outputs close to 0.5. Consequently, neither Discriminator predictions near 0.5 nor an objective value near $-\log 4$ is sufficient to establish that the generated distribution matches the real distribution or that a Nash equilibrium has been reached.

### Theoretical Equilibrium Versus Practical Convergence

The existence of an ideal mathematical equilibrium does not guarantee that neural network training will reach it.

In adversarial learning, every update to one network changes the optimization conditions of the other. Even when each network improves its own objective during an individual update, the overall training process may fail to converge.

Several factors limit the practical realization of the theoretical minimax solution.

| Factor | Practical limitation |
|---|---|
| Representational capacity | The Generator may be unable to represent the real distribution, or the Discriminator may fail to detect important distributional differences. |
| Training data | Limited or unrepresentative data may prevent the Generator from learning the diverse characteristics of the real distribution. |
| Gradient signal | An excessively effective Discriminator may provide a very weak learning signal to the Generator under the original minimax objective. |
| Optimization dynamics | Repeated responses to the opposing network may cause oscillation rather than convergence toward equilibrium. |

#### Weak Generator Gradient Signals

When the Discriminator distinguishes generated samples too easily, its predictions may approach:

```math
D(G(z))\approx 0
```

Under the original minimax Generator objective,

```math
J_G=
\mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]
```

the gradient with respect to the Generator's parameters can become very small.

A weak gradient signal makes it difficult for the Generator to determine effective parameter updates, potentially slowing its learning.

This demonstrates why a highly effective Discriminator does not necessarily produce a highly effective Generator.

#### Oscillating Optimization Dynamics

The two networks continually adapt to one another. An update that improves one network's objective can change the conditions under which the other network was previously optimized.

As a result, their parameters may repeatedly change without approaching a stable equilibrium.

Alternating optimization provides a practical method for training the two networks, but improvement during individual optimization steps does not guarantee convergence of the overall minimax game.

#### Alternative Adversarial Objectives

Some GAN variants address optimization difficulties by modifying the objective function itself.

Wasserstein GAN (WGAN), for example, uses the Wasserstein distance, which represents the minimum transportation cost required to transform the probability mass of one distribution into another.

Under appropriate conditions, this distance can provide useful learning signals even when the real and generated distributions do not overlap.

The significance of alternative objectives is that adversarial learning requires more than a mathematically desirable equilibrium. It also requires an objective function that provides useful optimization signals while the generated distribution is still far from the desired distribution.

The original GAN minimax formulation establishes distribution matching as the ideal outcome of adversarial learning. Its practical limitations demonstrate that the theoretical equilibrium and the optimization process used to approach it must be considered together.`

---

<a id="section-3"></a>
## 3. Gan Training Algorithms And Optimization

### GAN Training Algorithms and Optimization

Training a Generative Adversarial Network (GAN) requires coordinating two neural networks whose optimization objectives depend on each other. The Generator must learn to produce realistic samples, while the Discriminator must continuously adapt to the changing distribution of generated data.

Three mechanisms form the foundation of GAN training:

- **Non-Saturating Loss:** modifies the Generator's objective to alleviate gradient saturation during early training.
- **Alternating Optimization:** updates the Generator and Discriminator separately while temporarily fixing the parameters of the opposing network.
- **Backpropagation through the Discriminator:** transfers the learning signal from the Discriminator's output to the Generator's parameters.

Understanding these mechanisms explains how adversarial objectives are translated into practical parameter updates and why GAN training remains challenging even when both networks individually improve.

### Adversarial Optimization Structure

Unlike conventional supervised learning, GAN training does not provide a corresponding target sample for each Generator input. For example, when generating facial images, a particular random vector is not assigned a specific target face.

Instead, the Generator obtains its learning signal from the Discriminator.

Let $G$ denote the Generator, $D$ the Discriminator, $x$ a real sample, and $z$ a random input vector.

- $D(x)$ estimates the probability that a real sample is classified as real.
- $D(G(z))$ estimates the probability that a generated sample is classified as real.
- $1-D(G(z))$ estimates the probability that a generated sample is classified as fake.

These probabilities reflect the judgment of the current Discriminator rather than an absolute measurement of generated sample quality.

The original adversarial optimization problem is expressed as:

```math
\min_{\theta_g}\max_{\theta_d}V(D,G)
```

where

```math
V(D,G)=
\mathbb{E}_{x\sim p_{\mathrm{data}}}[\log D(x)]
+
\mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]
```

Here:

- $\theta_g$ represents the trainable Generator parameters.
- $\theta_d$ represents the trainable Discriminator parameters.
- $p_{\mathrm{data}}$ is the real data distribution.
- $p_z$ is the distribution from which random input vectors are sampled.
- $\mathbb{E}$ denotes an expectation over the corresponding probability distribution.

The Discriminator maximizes both terms because it must distinguish real samples from generated samples.

When optimizing the Generator with the Discriminator fixed, however, the first term does not depend on $\theta_g$. Consequently, only the second term is required for the original Generator optimization.

### Minimax Generator Loss and Gradient Saturation

During early training, the Generator often produces samples that lack the essential structures and characteristics of real data. The Discriminator can therefore distinguish generated samples relatively easily.

Although the Generator needs a strong learning signal in this situation, the original minimax objective can produce gradients that are too small for effective learning.

#### Original Generator Objective

The Generator minimizes the following loss under the original minimax formulation:

```math
L_G^{\mathrm{MM}}
=
\mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]
```

The superscript $\mathrm{MM}$ denotes the minimax formulation.

For an individual generated sample, define:

```math
q=D(G(z))
```

The corresponding sample loss is $\log(1-q)$.

As $q$ increases, this loss decreases. Minimizing the loss therefore encourages the Generator to produce samples that the Discriminator classifies as real.

However, a correct optimization direction does not necessarily provide a sufficiently large gradient.

#### Sigmoid and Logit Gradients

To understand gradient saturation, consider the Discriminator's output layer.

Let $a$ denote the logit, the real-valued quantity computed before applying the Sigmoid function.

```math
q=\sigma(a)=\frac{1}{1+e^{-a}}
```

The derivative of the Sigmoid function is:

```math
\frac{dq}{da}=q(1-q)
```

As $q$ approaches either $0$ or $1$, the Sigmoid derivative approaches zero.

The derivative of the minimax sample loss with respect to the output probability is:

```math
\frac{d\log(1-q)}{dq}
=
-\frac{1}{1-q}
```

Applying the chain rule gives:

```math
\frac{d\log(1-q)}{da}
=
\frac{d\log(1-q)}{dq}
\frac{dq}{da}
```

Substituting the derivatives:

```math
\frac{d\log(1-q)}{da}
=
-\frac{1}{1-q}\cdot q(1-q)
=
-q
```

This result reveals the central limitation of the original Generator loss.

When the Discriminator confidently identifies a generated sample as fake, $q$ approaches zero. Although the derivative with respect to $q$ approaches $-1$, the derivative with respect to the logit approaches zero.

```math
q\to 0
\quad\Longrightarrow\quad
\frac{d\log(1-q)}{da}\to 0
```

This phenomenon is known as **gradient saturation**.

Conversely, when $q$ approaches $1$, the magnitude of the logit gradient approaches $1$.

The original minimax Generator loss therefore provides relatively large output-stage gradients for samples that already fool the Discriminator, but small gradients for samples that the Discriminator confidently rejects.

This behavior can slow Generator improvement during the early stages of training.

### Non-Saturating GAN Loss

The Non-Saturating Loss addresses gradient saturation by changing the Generator's objective while preserving the Discriminator's original objective.

Rather than minimizing $\log(1-q)$, the Generator directly maximizes $\log q$.

Both objectives encourage an increase in $q$, but they produce different gradient magnitudes.

#### Non-Saturating Objective

The Generator's maximization objective becomes:

```math
\max_{\theta_g}
\mathbb{E}_{z\sim p_z}[\log D(G(z))]
```

Equivalently, the Generator minimizes the negative expectation:

```math
L_G^{\mathrm{NS}}
=
-\mathbb{E}_{z\sim p_z}[\log D(G(z))]
```

The superscript $\mathrm{NS}$ denotes the non-saturating formulation.

For an individual generated sample, the loss is $-\log q$.

Its derivative with respect to the output probability is:

```math
\frac{d[-\log q]}{dq}
=
-\frac{1}{q}
```

Applying the chain rule through the Sigmoid function:

```math
\frac{d[-\log q]}{da}
=
\frac{-1}{q}\cdot q(1-q)
```

Simplifying:

```math
\frac{d[-\log q]}{da}
=
-(1-q)
```

When $q$ approaches zero, the magnitude of $-1/q$ increases while the Sigmoid derivative decreases. Their product nevertheless approaches $-1$.

```math
q\to 0
\quad\Longrightarrow\quad
\frac{d[-\log q]}{da}\to -1
```

Consequently, the Generator can receive a substantial output-stage gradient even when the Discriminator confidently classifies its samples as fake.

#### Minimax Loss versus Non-Saturating Loss

| Property | Minimax Loss | Non-Saturating Loss |
|---|---|---|
| Individual sample loss | $\log(1-q)$ | $-\log q$ |
| Derivative with respect to probability $q$ | $-\frac{1}{1-q}$ | $-\frac{1}{q}$ |
| Derivative with respect to logit $a$ | $-q$ | $-(1-q)$ |
| Logit gradient magnitude at $q=0.01$ | 0.01 | 0.99 |
| Logit gradient magnitude at $q=0.50$ | 0.50 | 0.50 |
| Logit gradient magnitude at $q=0.99$ | 0.99 | 0.01 |

Suppose the Discriminator assigns a generated sample only a 1% probability of being real.

The magnitude of the logit gradient under the minimax objective is $0.01$, whereas the Non-Saturating Loss produces a magnitude of $0.99$.

The resulting ratio is:

```math
\frac{0.99}{0.01}=99
```

The Non-Saturating Loss provides a logit gradient 99 times larger without changing either network's parameters.

This comparison demonstrates that the mathematical form of a loss function can substantially influence the learning signal, even when the desired optimization direction remains unchanged.

Both formulations share the ideal goal of matching the generated data distribution to the real data distribution. However, they do not follow identical optimization trajectories.

Under the original minimax formulation, the two networks maximize and minimize the same objective. Under the non-saturating formulation, they optimize different objectives.

### Alternating Optimization and Minibatch Training

The Generator and Discriminator operate in a mutually dependent optimization process.

As the Generator improves, the characteristics of the generated samples change. As the Discriminator improves, the learning signal received by the Generator also changes.

Fully training one network before training the other would make it difficult to continuously account for these changes.

**Alternating Optimization** addresses this problem by fixing one network's parameters while updating the other, then reversing their roles.

#### Minibatch Gradient Estimation

Computing an expectation over an entire probability distribution for every parameter update is generally impractical.

Instead, GAN training uses minibatches of real samples and random input vectors.

A minibatch provides an estimate of the objective and its gradient. Because different randomly sampled minibatches can produce different gradient estimates, the resulting gradient is called a **stochastic gradient**.

Let $m$ denote the number of samples of each type in a minibatch.

#### Step 1: Discriminator Update

During the Discriminator update:

1. Fix the Generator parameters $\theta_g$.
2. Sample $m$ real data points from $p_{\mathrm{data}}$.
3. Sample $m$ random vectors from $p_z$.
4. Generate $m$ samples using the Generator.
5. Evaluate the real and generated samples using the Discriminator.
6. Update only the Discriminator parameters.

The Discriminator therefore processes a total of $2m$ samples.

Its minibatch objective is:

```math
\hat{J}_D
=
\frac{1}{m}
\sum_{i=1}^{m}
\left[
\log D(x^{(i)})
+
\log(1-D(G(z^{(i)})))
\right]
```

Here, $x^{(i)}$ is the $i$-th real sample and $z^{(i)}$ is the $i$-th random input vector.

Because the Discriminator maximizes this objective, its parameters can be updated using gradient ascent:

```math
\theta_d
\leftarrow
\theta_d+\eta_d\nabla_{\theta_d}\hat{J}_D
```

The learning rate $\eta_d$ determines how strongly the gradient influences each parameter update.

The notation $\nabla_{\theta_d}$ denotes the gradient with respect to the Discriminator parameters.

#### Step 2: Generator Update

After updating the Discriminator, its parameters are fixed.

A new minibatch of $m$ random vectors is sampled, and the Generator produces samples that are evaluated by the updated Discriminator.

Unlike the Discriminator, the Generator minimizes its loss using gradient descent.

For the original minimax formulation, the minibatch loss is:

```math
\hat{L}_G^{\mathrm{MM}}
=
\frac{1}{m}
\sum_{i=1}^{m}
\log(1-D(G(z^{(i)})))
```

The corresponding parameter update is:

```math
\theta_g
\leftarrow
\theta_g
-
\eta_g\nabla_{\theta_g}\hat{L}_G^{\mathrm{MM}}
```

When using the Non-Saturating Loss, only the loss function used to calculate the gradient changes:

```math
\hat{L}_G^{\mathrm{NS}}
=
-\frac{1}{m}
\sum_{i=1}^{m}
\log D(G(z^{(i)}))
```

The parameter update becomes:

```math
\theta_g
\leftarrow
\theta_g
-
\eta_g\nabla_{\theta_g}\hat{L}_G^{\mathrm{NS}}
```

Here, $\eta_g$ is the Generator learning rate.

Real samples are not directly included in the Generator loss calculation. Instead, the Generator indirectly learns their characteristics through the Discriminator, which has been trained on both real and generated samples.

#### Step 3: Complete Training Algorithm

A training iteration can consist of $k$ Discriminator updates followed by one Generator update.

The value $k$ is a hyperparameter that controls the training procedure rather than a parameter learned by either network.

The overall algorithm can be summarized as follows:

```text
Initialize Generator parameters
Initialize Discriminator parameters

Repeat until the training stopping condition is reached:

Repeat k times:

Sample a minibatch of real data
Sample a minibatch of random vectors
Generate fake samples

Compute the Discriminator objective
Update Discriminator parameters only

Sample a new minibatch of random vectors
Generate fake samples

Evaluate generated samples using the updated Discriminator
Compute the Generator loss
Backpropagate through the Discriminator and Generator
Update Generator parameters only
```

In practical implementations, optimizers such as Adam can replace basic gradient ascent and gradient descent to regulate parameter update magnitudes.

The Discriminator's maximization problem can also be converted into a minimization problem by negating its objective:

```math
\hat{L}_D=-\hat{J}_D
```

This allows both networks to use optimizers designed to minimize loss functions.

### Backpropagation through the Discriminator

The Generator loss is not calculated directly from the generated sample. It is calculated from the probability produced when the generated sample passes through the Discriminator.

Consequently, computing the Generator gradient requires differentiating the combined computation performed by both networks.

#### Forward and Backward Computation

During forward propagation, the random input vector is transformed into a generated sample, evaluated by the Discriminator, and converted into a loss.

```text
Forward propagation:

Random vector
|
v
Generator
|
v
Generated sample
|
v
Discriminator
|
v
Output probability
|
v
Generator loss
```

During backpropagation, derivatives are propagated in the reverse direction.

```text
Backward propagation:

Generator loss
|
v
Output probability derivative
|
v
Discriminator input derivative
|
v
Generator parameter derivatives
|
v
Generator parameter update
```

The Discriminator participates in gradient computation even though its parameters remain unchanged during the Generator update.

#### Chain Rule for the Generator Gradient

Define the generated sample as:

```math
u=G(z)
```

The Discriminator output is:

```math
q=D(u)
```

For the Non-Saturating Loss, the individual sample loss is:

```math
\ell_G=-\log q
```

The Generator parameters influence the loss through three derivative relationships:

- $\frac{\partial\ell_G}{\partial q}$ measures how the loss changes when the Discriminator's output probability changes.
- $\frac{\partial q}{\partial u}$ measures how the Discriminator's output changes when the generated sample changes.
- $\frac{\partial u}{\partial\theta_g}$ measures how the generated sample changes when the Generator parameters change.

Combining these relationships using the chain rule gives:

```math
\frac{\partial\ell_G}{\partial\theta_g}
=
\frac{\partial\ell_G}{\partial q}
\frac{\partial q}{\partial u}
\frac{\partial u}{\partial\theta_g}
```

Substituting the Non-Saturating Loss and the network functions:

```math
\frac{\partial\ell_G}{\partial\theta_g}
=
-\frac{1}{D(G(z))}
\frac{\partial D(u)}{\partial u}
\bigg|_{u=G(z)}
\frac{\partial G(z)}{\partial\theta_g}
```

The derivative of the Discriminator with respect to its input connects the Generator's loss to its trainable parameters.

#### Separating the Sigmoid and Internal Network Derivatives

The Discriminator output probability $q$ is obtained by applying the Sigmoid function to its logit $a$.

The Generator gradient can therefore be expanded further:

```math
\frac{\partial\ell_G}{\partial\theta_g}
=
\frac{\partial\ell_G}{\partial q}
\frac{\partial q}{\partial a}
\frac{\partial a}{\partial u}
\frac{\partial u}{\partial\theta_g}
```

Substituting the loss derivative and Sigmoid derivative:

```math
\frac{\partial\ell_G}{\partial\theta_g}
=
-\frac{1}{q}
\cdot q(1-q)
\frac{\partial a}{\partial u}
\frac{\partial u}{\partial\theta_g}
```

Simplifying:

```math
\frac{\partial\ell_G}{\partial\theta_g}
=
-(1-q)
\frac{\partial a}{\partial u}
\frac{\partial u}{\partial\theta_g}
```

This expression separates the complete Generator gradient into three components:

- The output-stage gradient determined by the loss function and Sigmoid.
- The derivative of the Discriminator logit with respect to the generated sample.
- The derivative of the generated sample with respect to the Generator parameters.

The Non-Saturating Loss directly improves the first component, but the complete gradient still depends on the other two.

#### Jacobians and Gradient Dimensions

Generated images contain multiple pixel values, and neural networks contain many trainable parameters. Their derivative relationships are therefore represented using vectors and matrices rather than individual scalar derivatives.

A matrix containing the derivatives of vector-valued outputs with respect to multiple inputs is called a **Jacobian**.

Suppose the generated sample $u$ contains $n$ elements and the Generator has $p$ trainable parameters.

| Derivative | Dimensions |
|---|---|
| $\frac{\partial\ell_G}{\partial q}$ | Scalar |
| $\frac{\partial q}{\partial a}$ | Scalar |
| $\frac{\partial a}{\partial u}$ | $1\times n$ |
| $\frac{\partial u}{\partial\theta_g}$ | $n\times p$ |
| $\frac{\partial\ell_G}{\partial\theta_g}$ | $1\times p$ |

The dimensional relationship of the matrix multiplication is:

```math
(1\times n)(n\times p)=1\times p
```

Each element of the resulting row vector represents the rate of change of the loss with respect to a corresponding Generator parameter.

Practical backpropagation computes the required derivative products efficiently without explicitly constructing the complete Jacobian matrices.

#### Limitations of the Non-Saturating Loss

The Non-Saturating Loss prevents the output-stage gradient from becoming small when the Discriminator confidently rejects generated samples.

However, the complete Generator gradient also contains:

```math
\frac{\partial a}{\partial u}
\frac{\partial u}{\partial\theta_g}
```

If derivatives within the Discriminator or Generator become very small, the complete gradient can still become small.

Therefore, the Non-Saturating Loss alleviates a particular form of gradient saturation but does not eliminate every possible cause of vanishing gradients.

### Parameter Freezing versus Gradient Detachment

Correctly implementing alternating optimization requires distinguishing between freezing parameters and disconnecting a differentiation path.

**Freezing parameters** means preventing their values from being updated.

**Gradient detachment** means separating a tensor from its preceding computational graph so that gradients are not propagated through that connection.

These operations serve different purposes during GAN training.

#### Discriminator Training Phase

During the Discriminator update, generated samples are used as inputs for classification.

The Generator parameters do not need to be updated. Consequently, generated samples can be detached from the Generator's computational graph to avoid unnecessary gradient computations.

```text
Generator --> Generated sample --[Detach]--> Discriminator --> Loss

Parameters updated
```

The Discriminator can still calculate gradients with respect to its own parameters.

#### Generator Training Phase

During the Generator update, the Discriminator parameters remain fixed, but the differentiation path through the Discriminator must remain intact.

```text
Generator --> Generated sample --> Discriminator --> Generator loss
^                                                      |
|                                                      |
+---------------- Gradient propagation ----------------+

Generator parameters updated
Discriminator parameters unchanged
```

Detaching the generated sample at this stage would prevent the Generator loss from providing gradients to the Generator parameters.

#### Comparison of the Two Training Phases

| Property | Discriminator Training | Generator Training |
|---|---|---|
| Data used | Real and generated samples | Generated samples |
| Backpropagation scope | Within the Discriminator | Through the Discriminator into the Generator |
| Updated parameters | $\theta_d$ | $\theta_g$ |
| Fixed parameters | $\theta_g$ | $\theta_d$ |
| Differentiation path connecting the Generator | May be detached | Must remain connected |

The central implementation principle is that **a network can remain differentiable even when its parameters are not being updated**.

During Generator training, the Discriminator acts as a differentiable evaluator that supplies the learning signal required to improve generated samples.

### Update Frequency and Training Balance

The relative optimization speeds of the Generator and Discriminator influence the quality of adversarial learning.

If the Discriminator learns too slowly, it may provide feedback before adequately learning the differences between real and generated samples. The Generator then updates its parameters using an incomplete evaluation.

Conversely, if the Discriminator improves substantially faster than the Generator, it may distinguish the two types of samples almost perfectly.

Even with the Non-Saturating Loss, Generator training can remain difficult if the Discriminator's input gradients fail to provide useful directions for improving generated samples.

Higher Discriminator classification accuracy therefore does not necessarily imply better overall GAN training.

#### Factors Affecting Training Balance

| Factor | Effect on adversarial optimization |
|---|---|
| Discriminator update count $k$ | Controls how many opportunities the Discriminator has to adapt before the next Generator update. |
| Learning rates $\eta_d$ and $\eta_g$ | Determine how strongly each network changes its parameters during an update. |
| Model capacity | Determines the complexity of the functions each network can represent. |
| Objective function | Determines the magnitude and direction of the gradients supplied to each network. |

For example, increasing $k$ from $1$ to $5$ gives the Discriminator five update opportunities while the Generator remains unchanged.

This can be useful when the Discriminator has not sufficiently adapted to the current generated data distribution.

However, increasing the update count does not necessarily solve limitations caused by insufficient model capacity or unsuitable learning signals.

Similarly, equal update counts do not imply equal optimization speeds. Different learning rates and objective functions can produce substantially different parameter changes.

There is no universally optimal value of $k$ for all GAN architectures and datasets.

Training balance means maintaining useful learning signals while both networks adapt to each other, rather than simply assigning them identical numbers of updates.

### Equilibrium and Convergence Limitations

At the ideal GAN equilibrium, the generated data distribution matches the real data distribution:

```math
p_g=p_{\mathrm{data}}
```

If real and generated samples are presented in equal proportions, the optimal Discriminator outputs:

```math
D(x)=0.5
```

for samples in regions where the matching distributions have probability mass or density.

However, observing Discriminator outputs close to $0.5$ during training is not sufficient to establish that the distributions match.

A Discriminator with insufficient model capacity or inadequate training may also produce similar probabilities.

Alternating optimization introduces an additional difficulty: whenever one network's parameters change, the optimization problem faced by the opposing network changes as well.

As a result:

- Improvement in an individual network's objective does not guarantee improvement in the complete adversarial system.
- Successful individual parameter updates do not guarantee convergence to an equilibrium.
- Repeated adaptation between the two networks can cause parameter oscillation and unstable training.

Unlike conventional optimization of a single fixed objective, GAN training involves interacting optimization processes whose objectives depend on the evolving state of another model.

The Non-Saturating Loss improves the Generator's output-stage learning signal, alternating optimization coordinates the parameter updates, and backpropagation connects the Discriminator's evaluation to the Generator's parameters. Together, these mechanisms make practical GAN training possible, but they do not guarantee stable convergence.`

---

<a id="section-4"></a>
## 4. Generative Model Quality Diversity And Evaluation

### Generative Model Quality and Diversity

Evaluating a generative model requires more than determining whether individual samples appear realistic. A successful model must also reproduce the variety of patterns, structures, and categories present in the real data distribution.

Unlike image classification, where each input has a corresponding ground-truth label, image generation generally has no unique ground-truth output. Evaluation must therefore examine both individual samples and the statistical properties of the generated sample population.

Consider a generative model trained on handwritten digits from 0 to 9. Its performance can be evaluated along two fundamental dimensions:

- **Sample Quality (Fidelity):** Whether generated digits have recognizable shapes and resemble genuine handwritten digits.
- **Sample Diversity:** Whether the model generates all ten digits and produces different handwriting styles within each digit class.

A model that concentrates on a few easily learned digits may generate realistic images while failing to reproduce the full data distribution. Conversely, expanding the generation range to include insufficiently learned patterns may reduce average sample quality.

This relationship is known as the **Quality–Diversity Trade-off**. Depending on the training state and sampling strategy, improving one dimension may degrade the other. However, this trade-off is not inevitable: learning the underlying data distribution more accurately can improve both quality and diversity simultaneously.

In GANs, **Mode Collapse** occurs when the generator concentrates on a limited subset of possible outputs. Because individual samples may still appear realistic, detecting mode collapse requires evaluating a sufficiently large collection of generated samples rather than inspecting a few selected images.

### Interpreting Quality and Diversity through Entropy

A pretrained image classifier provides one way to quantify the characteristics of generated images. Given a generated image, the classifier produces a probability distribution over possible classes.

Entropy measures the uncertainty associated with a probability distribution. For a distribution $q(y)$ over $K$ classes, entropy is defined as

```math
H(q)=-\sum_{y=1}^{K}q(y)\log q(y)
```

When the natural logarithm is used, entropy is measured in nats. Terms with zero probability are treated as zero according to their limiting value.

Entropy reaches its minimum of $0$ when all probability mass is concentrated in one class. It reaches its maximum of $\log K$ when all classes have equal probabilities.

#### Conditional Entropy: Classification Confidence

Let $X$ denote a randomly generated image and $Y$ denote the class determined according to the classifier's output distribution.

For a particular generated image $x$, the classifier produces the conditional class distribution $p(y\mid x)$.

Suppose a classifier distinguishes between handwritten digits 3 and 8:

| Generated image | Probability of 3 | Probability of 8 | Entropy |
|---|---:|---:|---:|
| Clearly recognizable digit 3 | 0.99 | 0.01 | 0.056 |
| Ambiguous digit | 0.50 | 0.50 | 0.693 |

The recognizable image produces a more concentrated probability distribution and therefore has lower entropy.

The entropy associated with a particular generated image is

```math
H(Y\mid X=x)=-\sum_{y=1}^{K}p(y\mid x)\log p(y\mid x)
```

To evaluate the overall classification confidence of a generative model, this quantity is averaged over its generated data distribution $p_g$:

```math
H(Y\mid X)=\mathbb{E}_{x\sim p_g}\left[H(Y\mid X=x)\right]
```

In practice, conditional entropy is estimated by generating a sufficiently large collection of images, calculating the entropy of each image's class distribution, and taking their arithmetic mean.

Low conditional entropy indicates that the classifier recognizes generated images with high confidence. It can therefore serve as an indirect indicator of sample quality.

However, classification confidence does not guarantee visual fidelity. A classifier can make incorrect predictions with high confidence, so low conditional entropy alone is insufficient to establish high generation quality.

#### Marginal Entropy: Class-Level Diversity

Even if every generated image is confidently classified, the generator may repeatedly produce the same digit.

To measure diversity across the generated population, the class probabilities are averaged across all generated images. The resulting distribution is called the **marginal distribution**.

Let $G(z)$ denote the image produced by the generator from latent input $z$, where $z$ is sampled from the latent distribution $p_z$.

The marginal class distribution can be expressed as

```math
p(y)=\mathbb{E}_{x\sim p_g}[p(y\mid x)]
=\mathbb{E}_{z\sim p_z}[p(y\mid G(z))]
```

Its entropy is

```math
H(Y)=-\sum_{y=1}^{K}p(y)\log p(y)
```

If all ten handwritten digits are generated in approximately equal proportions and classified confidently, each marginal class probability approaches $0.1$. The marginal entropy consequently approaches

```math
H(Y)=\log 10\approx 2.303
```

If the generator repeatedly produces only the digit 3 and the classifier recognizes it confidently, marginal entropy approaches zero.

The fundamental difference between conditional and marginal entropy lies in the order of computation:

- **Conditional Entropy:** Calculate the entropy of each image's class distribution, then average the resulting entropy values.
- **Marginal Entropy:** Average the class probability distributions across images, then calculate the entropy of the resulting distribution.

High marginal entropy does not necessarily indicate genuine sample diversity. If every generated image is ambiguous and receives approximately uniform class probabilities, marginal entropy can still be high.

A meaningful evaluation must therefore consider both classification confidence and class-level diversity.

### Inception Score (IS)

The **Inception Score (IS)** combines classification confidence and class-level diversity into a single evaluation metric. It uses a pretrained Inception network to obtain class probability distributions for generated images.

A desirable generator produces images with two complementary properties:

- Individual images have concentrated conditional class distributions $p(y\mid x)$.
- The generated population has a broadly distributed marginal class distribution $p(y)$.

The difference between these distributions is measured using Kullback–Leibler Divergence.

#### KL Divergence between Conditional and Marginal Distributions

For a generated image $x$, KL Divergence is calculated as

```math
D_{\mathrm{KL}}(p(y\mid x)\|p(y))
=
\sum_{y=1}^{K}
p(y\mid x)\log\frac{p(y\mid x)}{p(y)}
```

KL Divergence measures the difference between two probability distributions through a probability-weighted sum of logarithmic probability ratios.

It is zero when the distributions are identical and is generally asymmetric.

When a particular image is confidently assigned to a class whose marginal probability is relatively low, the corresponding probability ratio becomes large and contributes positively to the divergence.

If every generated image has the same conditional class distribution, that distribution is also the marginal distribution, resulting in zero KL Divergence.

#### Computing the Inception Score

The Inception Score is defined as

```math
\mathrm{IS}(G)=
\exp\left(
\mathbb{E}_{x\sim p_g}
\left[
D_{\mathrm{KL}}(p(y\mid x)\|p(y))
\right]
\right)
```

The computation proceeds as follows:

1. Generate a collection of images.
2. Pass each image through the pretrained Inception network.
3. Obtain the conditional class distribution for each image.
4. Average the conditional distributions to estimate the marginal distribution.
5. Calculate the KL Divergence between each conditional distribution and the marginal distribution.
6. Average the divergence values and apply the exponential function.

A larger average KL Divergence produces a higher Inception Score.

#### Relationship to Mutual Information

The Inception Score has a direct relationship with **Mutual Information**, which measures how much information about one random variable reduces uncertainty about another.

Taking the natural logarithm of the Inception Score gives

```math
\log\mathrm{IS}(G)
=
H(Y)-H(Y\mid X)
=
I(X;Y)
```

Here, $I(X;Y)$ represents the average reduction in class uncertainty obtained by observing the generated image.

This identity explains why IS increases when:

- Marginal entropy $H(Y)$ is high.
- Conditional entropy $H(Y\mid X)$ is low.

For a classifier with $K$ output classes, the theoretical range is

```math
1\leq\mathrm{IS}(G)\leq K
```

If every conditional class distribution equals the marginal distribution, mutual information is zero and the score reaches its minimum:

```math
\mathrm{IS}(G)=\exp(0)=1
```

If every image is classified with complete confidence and all classes occur equally often, mutual information reaches $\log K$, giving

```math
\mathrm{IS}(G)=\exp(\log K)=K
```

#### Limitations of Inception Score

IS measures diversity primarily at the class level and cannot adequately evaluate diversity within individual classes.

Consider a generator that memorizes exactly one handwritten image for each digit from 0 to 9. If it generates these ten images equally often and an ideal classifier recognizes every image with complete confidence, the generator achieves

```math
\mathrm{IS}(G)=10
```

Despite achieving the theoretical maximum, the generator cannot produce new handwriting styles.

Additional limitations include:

- IS does not directly compare generated samples with real samples.
- It favors uniform class probabilities even when the real data distribution is imbalanced.
- Its reliability depends on whether the pretrained classifier meaningfully represents the evaluation domain.
- High classifier confidence does not necessarily imply high visual quality.

These limitations motivate evaluation methods that directly compare the feature distributions of real and generated data.

### Fréchet Inception Distance (FID)

**Fréchet Inception Distance (FID)** measures the statistical difference between real and generated image distributions in a learned feature space.

Direct pixel comparisons can produce large differences when an object's position or shape changes slightly, even when the image remains realistic. FID instead compares features extracted by a pretrained neural network.

Whereas IS uses the classifier's final class probabilities, FID uses feature vectors obtained before the final classification layer. These vectors can retain information about shape, texture, object composition, and differences between images belonging to the same class.

A conventional FID implementation extracts 2,048-dimensional feature vectors from the `pool3` layer of a pretrained Inception v3 network.

The same feature extraction procedure is applied to both real and generated images.

#### Gaussian Approximation of Feature Distributions

Estimating the complete probability distribution of high-dimensional feature vectors is difficult. FID approximates each feature distribution using a multivariate Gaussian distribution.

A multivariate Gaussian is characterized by:

- **Mean Vector:** Represents the central location of the feature distribution.
- **Covariance Matrix:** Represents the variation of individual features and the relationships between features that vary together.

The real feature distribution is characterized by mean vector $\mu_r$ and covariance matrix $\Sigma_r$.

The generated feature distribution is characterized by mean vector $\mu_g$ and covariance matrix $\Sigma_g$.

FID compares these statistical properties rather than directly comparing individual images.

#### One-Dimensional Interpretation

When only one feature is considered, the mean vector becomes a scalar mean, and the covariance matrix becomes a scalar variance.

Let $\sigma_r$ and $\sigma_g$ denote the standard deviations of the real and generated feature distributions. Their variances are $\sigma_r^2$ and $\sigma_g^2$, respectively.

The one-dimensional FID becomes

```math
\mathrm{FID}
=
(\mu_r-\mu_g)^2
+
(\sigma_r-\sigma_g)^2
```

The first term measures the difference between the centers of the distributions. The second measures the difference between their spreads.

Suppose the real feature distribution has mean $5$ and standard deviation $2$, while the generated feature distribution has mean $6$ and standard deviation $1$.

Then

```math
\mathrm{FID}
=
(5-6)^2+(2-1)^2
=
2
```

The difference between the distribution centers contributes $1$, and the difference between their spreads contributes another $1$.

This example illustrates how a generator can be penalized for both inaccurate average features and insufficient feature variation.

#### Multidimensional FID

In a multidimensional feature space, evaluation must account for both individual feature variations and relationships between different features.

The general FID expression is

```math
\mathrm{FID}
=
\|\mu_r-\mu_g\|_2^2
+
\mathrm{Tr}\left(
\Sigma_r+\Sigma_g
-
2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}
\right)
```

The two terms have distinct interpretations.

**Mean difference:**

```math
\|\mu_r-\mu_g\|_2^2
```

This is the squared Euclidean distance between the real and generated mean feature vectors. It increases as the average characteristics of generated images diverge from those of real images.

**Covariance difference:**

```math
\mathrm{Tr}\left(
\Sigma_r+\Sigma_g
-
2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}
\right)
```

This term measures differences in the covariance structures of the two distributions.

Even when their mean vectors are identical, the covariance term can remain positive if generated features occupy a narrower range or exhibit different relationships between features.

The operator $\mathrm{Tr}$ denotes the trace of a matrix, calculated by summing its diagonal elements. The exponent $1/2$ denotes a matrix square root.

The matrix square roots allow the comparison to account for how multiple features vary together.

The complete FID expression corresponds to the squared 2-Wasserstein distance between the two Gaussian distributions. It is therefore connected to the minimum transport cost required to transform one probability distribution into another under a squared-distance cost.

#### Interpreting FID

Unlike Inception Score, **lower FID is better**.

FID becomes zero when the real and generated feature distributions have identical mean vectors and covariance matrices.

A generator that concentrates on a limited subset of real images may produce a different feature mean or a narrower covariance structure. FID can therefore respond to insufficient diversity, including differences within individual classes that IS may overlook.

However, FID has several important limitations:

- Different probability distributions can have identical means and covariance matrices.
- The Gaussian approximation does not capture every property of the underlying feature distribution.
- Finite evaluation samples introduce estimation errors into the calculated means and covariance matrices.
- Image characteristics that are poorly represented by the feature extraction network may not be adequately reflected in the score.

Consequently, even an FID of zero does not establish that the complete real and generated data distributions are identical.

### Precision, Recall, and F1 Score

IS and FID are convenient for comparing generative models using a single numerical score. However, when a score deteriorates, it can be difficult to determine whether the primary problem is insufficient sample quality or incomplete coverage of the real data distribution.

**Precision and Recall** address this limitation by evaluating generation performance in two complementary directions.

#### Precision and Recall in Feature Space

Real and generated images are mapped into a common feature space using the same feature extraction function.

Each image becomes a point whose coordinates correspond to its extracted feature values. Images with similar characteristics may occupy nearby positions.

The regions occupied by real and generated feature vectors can then be compared:

- **Precision:** The proportion of generated samples that fall within the estimated real-data feature region. It measures the generator's ability to produce samples resembling real data.
- **Recall:** The proportion of real samples that fall within the estimated generated-data feature region. It measures the generator's ability to reproduce the variety of patterns present in real data.

Precision primarily reflects fidelity, whereas recall primarily reflects coverage.

#### Estimating Feature Regions with k-Nearest Neighbors

The boundaries of real and generated feature regions are not explicitly known. Only finite collections of observed feature vectors are available.

A representative approach estimates these regions using **k-Nearest Neighbors (k-NN)**.

For each feature vector:

1. Calculate its distance to the other feature vectors in the same dataset, excluding itself.
2. Identify its $k$-th nearest neighbor.
3. Use the distance to that neighbor as the radius of a spherical region centered on the feature vector.
4. Combine the regions associated with all feature vectors to estimate the region occupied by the dataset.

In densely populated parts of the feature space, the radius is relatively small because nearby neighbors are readily available.

In sparsely populated parts, the radius becomes larger because a wider region is needed to reach the $k$-th neighbor.

Applying this procedure independently to real and generated feature vectors produces two estimated regions:

- $\mathcal{M}_r$: Estimated real-data feature region.
- $\mathcal{M}_g$: Estimated generated-data feature region.

Let $\phi$ denote the feature extraction function, $N_r$ the number of real samples, and $N_g$ the number of generated samples.

The individual real and generated images are represented by $x_r^{(i)}$ and $x_g^{(i)}$, respectively.

The indicator function $\mathbf{1}[\cdot]$ returns $1$ when its condition is satisfied and $0$ otherwise.

Precision is estimated as

```math
\mathrm{Precision}
\approx
\frac{1}{N_g}
\sum_{i=1}^{N_g}
\mathbf{1}[\phi(x_g^{(i)})\in\mathcal{M}_r]
```

Each generated sample is tested for membership in the estimated real-data region. The number of successful membership tests is divided by the total number of generated samples.

Recall is estimated as

```math
\mathrm{Recall}
\approx
\frac{1}{N_r}
\sum_{i=1}^{N_r}
\mathbf{1}[\phi(x_r^{(i)})\in\mathcal{M}_g]
```

Each real sample is tested for membership in the estimated generated-data region. The number of successful membership tests is divided by the total number of real samples.

Both metrics range from $0$ to $1$.

Importantly, these quantities measure proportions of samples satisfying region membership conditions. They do not directly measure the overlapping volume of the two estimated regions.

#### Four Combinations of Precision and Recall

Suppose the real dataset consists of triangle images with different sizes, orientations, and shapes.

The four combinations of high and low precision and recall reveal different generation behaviors.

| Precision | Recall | Interpretation |
|---|---|---|
| High | High | Generates realistic triangles while reproducing a wide variety of sizes, orientations, and shapes. |
| High | Low | Generates realistic triangles but concentrates on a limited subset of orientations or shapes. |
| Low | High | Covers many real triangle types but also produces distorted or noisy images. |
| Low | Low | Produces few realistic triangles and fails to reproduce much of the real data variety. |

High precision combined with low recall can indicate mode collapse. The generator produces convincing samples but fails to cover important parts of the real distribution.

Low precision combined with high recall indicates broad coverage accompanied by a substantial proportion of unrealistic outputs.

#### Limitations of Precision and Recall

The reliability of these metrics depends on how accurately the feature regions are estimated.

If the neighborhood parameter $k$ is excessively large, the estimated regions may extend into locations where real data does not actually occur.

Furthermore, high precision and high recall do not guarantee that the probability densities of real and generated data are identical.

Two distributions may occupy similar feature regions while assigning substantially different probabilities to individual patterns within those regions.

Precision and recall therefore complement FID:

- Precision and recall examine sample membership in estimated feature regions.
- FID examines statistical differences between feature distributions.

#### F1 Score: Balancing Fidelity and Coverage

The **F1 Score** combines precision and recall into a single value using their harmonic mean:

```math
F_1
=
2\frac{
\mathrm{Precision}\cdot\mathrm{Recall}
}{
\mathrm{Precision}+\mathrm{Recall}
}
```

Unlike the arithmetic mean, the harmonic mean is strongly affected by the smaller of its two inputs. It therefore penalizes models that perform well in only one evaluation dimension.

Consider two generative models:

| Model | Precision | Recall | Arithmetic Mean | F1 Score |
|---|---:|---:|---:|---:|
| Model A | 0.9 | 0.3 | 0.6 | 0.45 |
| Model B | 0.6 | 0.6 | 0.6 | 0.60 |

For Model A,

```math
F_1
=
2\frac{0.9\cdot0.3}{0.9+0.3}
=
0.45
```

For Model B,

```math
F_1
=
2\frac{0.6\cdot0.6}{0.6+0.6}
=
0.6
```

Although both models have the same arithmetic mean, Model B receives a higher F1 Score because its fidelity and coverage are more balanced.

When precision and recall are both zero, the F1 Score is conventionally defined as zero.

F1 treats precision and recall as equally important. Applications that prioritize one dimension over the other must examine the individual metrics rather than relying exclusively on F1.

### Comparing Generative Model Evaluation Metrics

Different evaluation metrics examine different properties of generated data. Some use classification probabilities, others compare feature statistics, and others measure coverage through feature-region membership.

| Metric | Primary Measurement | Preferred Direction | Main Limitation |
|---|---|---|---|
| Conditional Entropy | Classification uncertainty of individual generated images | Lower | Classifier confidence does not guarantee fidelity. |
| Marginal Entropy | Distribution of classes across generated images | Higher for class uniformity | Does not adequately capture real class proportions or within-class diversity. |
| Inception Score | Classification confidence and class-level diversity | Higher | Does not directly compare real and generated distributions. |
| FID | Statistical difference between real and generated feature distributions | Lower | Relies on a Gaussian approximation using means and covariances. |
| Precision | Fidelity of generated samples to real-data characteristics | Higher | Does not measure complete coverage of the real distribution. |
| Recall | Coverage of the real-data feature region | Higher | Does not guarantee the quality of all generated samples. |
| F1 Score | Balance between precision and recall | Higher | Does not identify which individual metric is deficient. |

No single metric fully characterizes the quality, diversity, and distributional accuracy of a generative model.

#### Diagnosing Performance during Training

Evaluating a generative model at regular training intervals makes it possible to analyze how its generation behavior changes over time.

Several combinations of metric changes are particularly informative:

- **Decreasing FID with increasing precision and recall:** Provides evidence that overall generation performance is improving.
- **Increasing precision with consistently decreasing recall:** Suggests that the generator may be concentrating on a limited subset of easily generated patterns.
- **High precision with low recall:** Indicates that realistic outputs are being produced without sufficient coverage of the real distribution.
- **High recall with low precision:** Indicates that the generator covers a broad range of patterns but also produces unrealistic samples.

These observations can help evaluate the effects of changes to model architecture, training algorithms, and sampling strategies.

#### Selecting Metrics According to Application Requirements

The relative importance of quality and diversity depends on the intended application.

For applications requiring realistic image generation, achieving sufficiently high precision is important.

When generative models are used to supplement underrepresented patterns in training datasets, recall becomes particularly important because the generator must reproduce a broad range of real-data characteristics.

Rare patterns require additional attention. Their limited frequency in the real dataset may cause them to have only a small influence on aggregate evaluation scores. Their reproduction performance should therefore be examined separately when they are important to the application.

#### Ensuring Consistent and Reliable Evaluation

Meaningful comparisons between generative models require consistent evaluation conditions.

The following elements should remain consistent across experiments:

- Real reference dataset.
- Pretrained feature extraction network.
- Image preprocessing procedure.
- Number of evaluation samples.
- Evaluation algorithms.
- Neighborhood parameter $k$ when estimating precision and recall.

When random sample selection introduces substantial variation, evaluation should be repeated to examine both the average result and its range of variation.

Quantitative evaluation should also be accompanied by qualitative inspection of generated images. Semantic errors and localized shape distortions may not be adequately reflected in numerical metrics.

A reliable evaluation framework combines complementary measurements of classification confidence, feature distribution similarity, sample fidelity, and distribution coverage. This makes it possible not only to compare generative models but also to identify which aspects of their generation behavior require improvement.`

---

<a id="section-5"></a>
## 5. Gan Training Instability And Stabilization

### GAN Training Instability and Stabilization

GAN training is inherently challenging because the Generator and Discriminator optimize their objectives against opponents whose behavior continuously changes. Unlike conventional supervised learning, where the target remains fixed throughout training, adversarial learning involves two interconnected optimization processes.

A particularly important failure mode is **Mode Collapse**, in which the Generator produces realistic samples but fails to reproduce the diversity of the real data distribution.

Three major approaches address different aspects of GAN training instability:

- **Unrolled GAN:** Anticipates the Discriminator's response when updating the Generator.
- **Wasserstein GAN (WGAN):** Improves the learning objective by using a more informative distance between probability distributions.
- **Spectral Normalization:** Controls the sensitivity of the Discriminator or Critic to changes in its input.

### Why GAN Training Becomes Unstable

The original GAN objective is formulated as a minimax optimization problem:

```math
\min_G\max_D V(D,G)
```

Here, $G$ represents the Generator, $D$ represents the Discriminator, and $V(D,G)$ is the adversarial objective function.

The Discriminator attempts to maximize this objective, while the Generator attempts to minimize it. Ideally, the Generator should produce samples that remain difficult to distinguish from real data even when the Discriminator responds optimally.

In practice, computing the opponent's optimal parameters at every training step is computationally impractical. GANs therefore commonly employ **Alternating Optimization**, updating one network while holding the parameters of the other fixed.

An update that improves the Generator's objective against the current Discriminator may no longer be beneficial after the Discriminator changes its parameters. The same dependency applies in the opposite direction.

Several problems can arise from this interaction:

- **Moving optimization targets:** Each network continuously changes the objective landscape experienced by the other.
- **Gradient Saturation:** Under the original minimax Generator objective, a Discriminator that confidently rejects generated samples can produce very small gradients with respect to the Generator's parameters.
- **Insufficient learning signals:** A poorly trained Discriminator may fail to provide enough information for the Generator to improve its outputs.
- **Oscillation:** The networks may repeatedly change their strategies instead of converging toward a stable equilibrium.
- **Loss of diversity:** Improvements in individual sample quality do not necessarily imply that the Generator has learned the entire data distribution.

Training instability is therefore not simply a matter of minimizing a difficult loss function. It arises from the interaction between two evolving optimization processes.

### Mode Collapse and Loss of Generative Diversity

A **Mode** is a local maximum of a probability density function. In generative modeling, the term is also commonly used to describe a region of concentrated probability mass surrounding such a maximum.

Consider a GAN trained on handwritten digits from 0 to 9. The real data distribution contains different digit categories and variations in handwriting styles. A successful Generator must reproduce both realistic images and this underlying diversity.

The Generator transforms a randomly sampled input vector $z$ into a generated sample $G(z)$. Different latent inputs are expected to produce diverse outputs. Under Mode Collapse, however, many distinct inputs may be mapped to nearly identical samples:

```math
z_1\neq z_2,\qquad G(z_1)\approx G(z_2)
```

The fact that two different inputs produce similar outputs is not necessarily problematic. Mode Collapse occurs when this behavior becomes widespread enough that substantial regions of the real data distribution are no longer represented.

#### Complete and Partial Mode Collapse

| Type | Characteristics | Handwritten digit example |
|---|---|---|
| Complete Mode Collapse | Most latent inputs produce essentially identical samples or an extremely restricted category. | The Generator repeatedly produces a particular handwritten version of the digit 6. |
| Partial Mode Collapse | Multiple categories or variations are generated, but some modes remain missing. | The Generator produces diverse versions of digits 2, 4, and 6 while rarely generating other digits. |

Partial Mode Collapse is more common in practical training than complete collapse.

Even if every generated image appears realistic, the model cannot be considered successful if it systematically excludes substantial portions of the target distribution.

#### Why the Generator Concentrates on Particular Modes

Suppose the current Discriminator incorrectly identifies generated images of the digit 6 as real.

The Generator can improve its immediate objective by producing more images of the digit 6 instead of improving its ability to generate other digits.

After the Discriminator learns to recognize these repeatedly generated images as fake, the Generator may shift its attention to another digit category.

This creates a recurring pattern:

1. The Generator discovers a mode that exploits the current Discriminator.
2. Generated samples become concentrated around that mode.
3. The Discriminator learns to reject those samples.
4. The Generator shifts toward another temporarily advantageous mode.

Although different categories may appear throughout training, the Generator at any particular training step may fail to represent the complete data distribution.

#### The Difference Between Maximin and Minimax

Exploiting the current Discriminator and producing samples that remain convincing after the Discriminator adapts are fundamentally different optimization strategies.

This distinction is related to the general inequality between maximin and minimax optimization:

```math
\underbrace{\max_D\min_G V(D,G)}_{\mathrm{Maximin}}
\leq
\underbrace{\min_G\max_D V(D,G)}_{\mathrm{Minimax}}
```

- **Maximin:** For each Discriminator, determine the Generator's optimal minimizing response, then select the Discriminator that maximizes the resulting objective.
- **Minimax:** For each Generator, determine the Discriminator's optimal maximizing response, then select the Generator that minimizes the resulting objective.

The two optimization problems do not necessarily have the same value.

The original GAN objective is minimax. However, during ordinary alternating optimization, the Generator takes a minimizing step while treating the current Discriminator parameters as fixed.

This resembles the inner minimization of the maximin formulation, but it does not mean that alternating optimization solves the complete maximin problem.

The distinction helps explain why optimizing against the current opponent can encourage temporarily advantageous generation strategies.

Nevertheless, optimization order alone does not explain every occurrence of Mode Collapse. Other contributing factors include insufficient training data diversity, limited Generator capacity, imbalanced learning speeds, and properties of the adversarial objective.

### Unrolled GAN: Anticipating the Discriminator's Response

Unrolled GAN addresses the tendency of the Generator to exploit temporary weaknesses in the Discriminator.

Instead of evaluating a generation strategy exclusively against the current Discriminator, it estimates how the Discriminator would respond after additional optimization steps.

Computing the exact optimal response would be impractical. Unrolled GAN approximates this response by performing a finite sequence of virtual Discriminator updates.

#### Virtual Discriminator Updates

Let $\theta_g$ denote the Generator parameters and $\theta_d^{(0)}$ denote a temporary copy of the current Discriminator parameters.

The adversarial objective can be expressed as $V(\theta_d,\theta_g)$.

With the Generator parameters held fixed, one virtual Discriminator update is defined as:

```math
\theta_d^{(j+1)}
=
\theta_d^{(j)}
+
\eta_d\nabla_{\theta_d^{(j)}}V(\theta_d^{(j)},\theta_g)
```

where:

- $j$ is the virtual optimization step.
- $\theta_d^{(j)}$ represents the Discriminator parameters after $j$ virtual updates.
- $\eta_d$ is the Discriminator learning rate.
- $\nabla_{\theta_d^{(j)}}V$ is the gradient of the adversarial objective with respect to the current virtual Discriminator parameters.

Because the Discriminator maximizes the objective, the update follows the gradient ascent direction.

Repeating this process $K$ times produces a virtual Discriminator that has adapted to the current Generator.

The actual Discriminator parameters are not modified by these virtual updates.

#### The Unrolled Generator Objective

The Generator evaluates its objective using the virtually updated Discriminator:

```math
L_G^{(K)}(\theta_g)
=
V(\theta_d^{(K)}(\theta_g),\theta_g)
```

Here, $L_G^{(K)}$ is the objective minimized by the Generator, and $\theta_d^{(K)}(\theta_g)$ represents the Discriminator parameters obtained after $K$ virtual optimization steps.

The explicit dependency on $\theta_g$ is important. Changing the Generator parameters affects not only the generated samples but also the Discriminator's virtual response to those samples.

#### Differentiating Through the Discriminator's Response

Using the Chain Rule, the Generator gradient can be decomposed into two components:

```math
\nabla_{\theta_g}L_G^{(K)}
=
\nabla_{\theta_g}V
+
\left(
\frac{\partial\theta_d^{(K)}}{\partial\theta_g}
\right)^T
\nabla_{\theta_d}V
```

The two terms have different meanings:

- **Direct gradient:** The first term measures how changing the Generator parameters affects the objective when the virtually updated Discriminator parameters are treated as fixed.
- **Indirect gradient:** The second term measures how changing the Generator parameters affects the Discriminator's virtual optimization trajectory and how that response subsequently affects the objective.

The matrix

```math
\frac{\partial\theta_d^{(K)}}{\partial\theta_g}
```

describes the dependency of the virtually updated Discriminator parameters on the Generator parameters. The superscript $T$ denotes matrix transposition.

Both gradients of $V$ are evaluated using the Discriminator parameters obtained after the final virtual update and the current Generator parameters.

When $K=0$, no virtual optimization is performed. The Discriminator parameters are treated as independent of changes in the Generator parameters, so the indirect gradient disappears. With the same objective function, the resulting Generator update becomes equivalent to the ordinary GAN update.

#### Unrolling Versus Multiple Discriminator Updates

Unrolled GAN is not equivalent to simply training the Discriminator several times before updating the Generator.

| Method | Discriminator treatment during the Generator update |
|---|---|
| Ordinary alternating optimization | The updated Discriminator parameters are treated as fixed. |
| Multiple actual Discriminator updates | The Discriminator receives additional training, but its parameters are still treated as fixed during the Generator update. |
| Unrolled GAN | The Generator gradient includes the dependency of the virtual Discriminator updates on the Generator parameters. |

The defining feature of Unrolled GAN is backpropagation through the virtual optimization process.

If concentrating on a particular mode would allow the Discriminator to reject the resulting samples after additional training, the Generator can account for that anticipated response before committing to the strategy.

This can reduce repeated movement between individual modes and encourage the Generator to represent multiple modes simultaneously.

#### Limitations of Unrolled GAN

Increasing $K$ requires differentiation through more virtual optimization steps, increasing computational and memory requirements.

Furthermore, a finite sequence of virtual updates is only an approximation of the Discriminator's optimal or future response.

Consequently, Unrolled GAN does not guarantee convergence or the elimination of Mode Collapse.

### Wasserstein GAN: Improving the Distance Between Distributions

Wasserstein GAN addresses instability by changing how the adversarial objective measures the difference between real and generated data distributions.

Under an ideal Discriminator, the original GAN minimax objective is related to the **Jensen-Shannon Divergence (JS Divergence)**.

When the supports of two distributions are completely disjoint, their JS Divergence reaches the same maximum value regardless of their relative positions.

This can make it difficult to obtain useful information about how the generated distribution should move toward the real distribution.

#### Why Distribution Geometry Matters

Consider a one-dimensional example:

- The real distribution is concentrated entirely at position 0.
- The generated distribution is initially concentrated at position 5.
- The Generator subsequently moves its output to position 3.

The generated distribution has clearly moved closer to the real distribution. Nevertheless, the distributions remain disjoint, so their JS Divergence does not reflect this improvement.

A distance based on the cost of transporting probability mass behaves differently. The required movement decreases from 5 to 3, providing information about the improvement even though the distributions do not overlap.

WGAN uses this principle to obtain more informative learning signals.

#### Optimal Transport and Wasserstein Distance

A probability distribution can be viewed as a total probability mass of 1 distributed across different locations.

Transforming one distribution into another requires transporting probability mass between locations. Different transportation plans may produce different total costs.

**Optimal Transport** seeks the transportation plan with the smallest total cost.

When the transportation cost is defined by the distance between locations, the minimum expected transportation cost defines the first Wasserstein Distance, also known as the **Earth Mover's Distance**.

```math
W_1(p_{\mathrm{data}},p_g)
=
\inf_{\gamma\in\Pi(p_{\mathrm{data}},p_g)}
\mathbb{E}_{(x,y)\sim\gamma}
\left[
\lVert x-y\rVert_2
\right]
```

The notation has the following interpretation:

- $p_{\mathrm{data}}$ is the real data distribution.
- $p_g$ is the distribution produced by the Generator.
- $x$ and $y$ represent locations associated with real and generated data, respectively.
- $\lVert x-y\rVert_2$ is the Euclidean distance between the two locations and defines the transportation cost per unit of probability mass.
- $\gamma$ is a transportation plan represented as a joint probability distribution.
- $\Pi(p_{\mathrm{data}},p_g)$ is the set of all joint distributions whose marginal distributions are $p_{\mathrm{data}}$ and $p_g$.
- $\inf$ denotes the infimum, or greatest lower bound, of the possible expected transportation costs.

A valid transportation plan must preserve both original distributions as its marginals. Summing or integrating over $y$ recovers $p_{\mathrm{data}}$, while summing or integrating over $x$ recovers $p_g$.

If a transportation plan achieves the infimum, its expected cost equals the Wasserstein Distance.

#### The 1-Lipschitz Constraint

Directly computing transportation plans for high-dimensional image distributions is difficult.

WGAN instead uses an alternative representation involving a real-valued scoring function $f$.

The difference between the average scores assigned to real and generated samples provides a basis for estimating the distance between their distributions.

However, the scoring function must be constrained.

Adding the same constant to every score does not change the difference between average scores. In contrast, multiplying a function with a positive score difference by 10 or 100 increases that difference without changing either data distribution.

An unconstrained scoring function therefore cannot provide a meaningful measure of distribution distance.

A Lipschitz constant bounds how rapidly a function's output can change relative to changes in its input.

For a 1-Lipschitz function, the following condition must hold:

```math
|f(x)-f(y)|
\leq
\lVert x-y\rVert_2
```

For example, if the distance between two inputs is 2, the absolute difference between their scores cannot exceed 2.

This constraint must hold for every pair of inputs.

#### Kantorovich-Rubinstein Duality

The Wasserstein Distance can be expressed using the largest difference in expected scores obtainable from a 1-Lipschitz function.

This alternative formulation follows from Kantorovich-Rubinstein Duality:

```math
W_1(p_{\mathrm{data}},p_g)
=
\sup_{\lVert f\rVert_L\leq 1}
\left(
\mathbb{E}_{x\sim p_{\mathrm{data}}}[f(x)]
-
\mathbb{E}_{z\sim p_z}[f(G(z))]
\right)
```

Here:

- $\lVert f\rVert_L$ denotes the smallest Lipschitz constant of $f$.
- $p_z$ is the probability distribution from which the Generator's latent inputs are sampled.
- The first expectation represents the average score assigned to real samples.
- The second expectation represents the average score assigned to generated samples.
- $\sup$ denotes the supremum, or least upper bound, of the achievable score differences.

If a function achieves the supremum, the supremum equals the maximum score difference.

This dual representation replaces the direct search over transportation plans with optimization over constrained scoring functions.

#### The Critic and Generator

WGAN implements the scoring function $f$ using a neural network called the **Critic**.

Unlike the original GAN Discriminator, which outputs a probability between 0 and 1, the Critic outputs a real-valued score.

| Property | Original GAN Discriminator | WGAN Critic |
|---|---|---|
| Output | Probability between 0 and 1 | Real-valued score |
| Primary objective | Distinguish real samples from generated samples | Approximate the Wasserstein Distance |
| Interpretation | Probability that an input is real | Contribution to the difference in expected scores |
| Function constraint | Not defined by the Wasserstein dual formulation | Requires Lipschitz control |

The Critic and Generator are optimized as follows:

- **Critic training:** Increase the difference between the average score assigned to real samples and the average score assigned to generated samples while maintaining the Lipschitz constraint.
- **Generator training:** Hold the Critic parameters fixed and update the Generator to increase the average score assigned to generated samples.

If the Critic approximates the Wasserstein Distance sufficiently well, increasing the generated samples' average score encourages the generated distribution to move closer to the real distribution.

#### Weight Clipping

The original WGAN uses **Weight Clipping** to constrain the Critic's parameters within a fixed range.

This indirectly limits the growth of the neural network's Lipschitz constant.

However, bounding individual weight values does not guarantee that the Lipschitz constant of the entire network is exactly 1 or less.

Excessively restrictive clipping can also reduce the Critic's representational capacity, limiting its ability to approximate the distribution distance.

#### Benefits and Limitations of WGAN

When a small change in Generator parameters produces a sufficiently small average displacement of generated samples for the same latent inputs, the Wasserstein Distance also changes by a small amount.

This continuity increases the likelihood of obtaining useful gradient signals even when the real and generated distributions do not overlap.

The expected score difference produced by a sufficiently trained Critic can also be used to monitor training progress.

However, several limitations remain:

- Continuity does not guarantee smooth or useful gradients at every point.
- A finite neural network cannot represent every possible 1-Lipschitz function.
- The quality of the distance approximation depends on how well the Critic is trained.
- The method used to enforce the Lipschitz constraint affects both approximation accuracy and training stability.

WGAN improves the adversarial learning objective, but it does not guarantee convergence or complete coverage of the real data distribution.

### Spectral Normalization: Controlling Network Sensitivity

Spectral Normalization addresses instability by controlling how strongly a neural network amplifies changes in its input.

The Generator receives learning signals through gradients propagated from the Discriminator or Critic. If a small input change produces an excessively large output change, the gradients propagated to the Generator may become excessively large, making parameter updates unstable.

Spectral Normalization limits this amplification by controlling the weight matrices of individual network layers.

#### Spectral Norm

A linear neural network layer transforms an input vector using a weight matrix $W$.

Depending on the direction of the input vector, the transformation may increase or decrease its length by different factors.

The **Spectral Norm** is the largest possible amplification factor across all input directions:

```math
\sigma(W)
=
\max_{\lVert v\rVert_2=1}
\lVert Wv\rVert_2
```

where:

- $v$ is an input vector with unit Euclidean norm.
- $Wv$ is the transformed vector.
- $\sigma(W)$ is the maximum output vector length obtainable from a unit-length input.

Restricting the input vectors to unit length allows their output lengths to be compared directly.

The Spectral Norm equals the largest singular value of $W$. Singular values describe the factors by which a matrix changes vector lengths along particular mutually orthogonal directions.

For example, if the Spectral Norm of a weight matrix is 4, the corresponding linear transformation can amplify differences between input vectors by a factor of at most 4.

#### Normalizing the Weight Matrix

Spectral Normalization divides a nonzero weight matrix by its Spectral Norm:

```math
\overline{W}_{\mathrm{SN}}
=
\frac{W}{\sigma(W)}
```

The normalized matrix $\overline{W}_{\mathrm{SN}}$ has a Spectral Norm of 1 when the original Spectral Norm is computed exactly.

For example, dividing a matrix whose Spectral Norm is 4 by 4 reduces its maximum amplification factor to 1.

Because every matrix element is scaled by the same factor, the relative structure of the weight matrix is preserved while its overall transformation magnitude is controlled.

#### Controlling the Lipschitz Constant of a Neural Network

Neural networks consist of multiple interconnected transformations.

If one layer amplifies an input difference, subsequent layers may amplify that difference further.

For example:

- A first layer amplifies input differences by a factor of at most 2.
- A second layer amplifies input differences by a factor of at most 3.
- Their sequential composition can amplify differences by a factor of at most 6.

The actual amplification depends on the directions of the transformed vectors, but it cannot exceed the product of the individual maximum amplification factors.

For a sequential neural network whose activation functions are all 1-Lipschitz, the following bound holds:

```math
\lVert D\rVert_L
\leq
\prod_{\ell=1}^{L}\sigma(W_\ell)
```

where:

- $D$ denotes the entire neural network.
- $\lVert D\rVert_L$ is its smallest Lipschitz constant.
- $L$ is the number of linear layers.
- $\ell$ is the layer index.
- $W_\ell$ is the weight matrix of layer $\ell$.
- $\sigma(W_\ell)$ is the Spectral Norm of that weight matrix.

If every weight matrix is normalized to have a Spectral Norm of exactly 1, the Lipschitz constant of a network satisfying these architectural assumptions is bounded by 1.

This provides a connection between layer-level weight normalization and network-level sensitivity control.

#### Architectural Limitations

The product bound applies under the stated assumptions of sequentially connected linear layers and 1-Lipschitz activation functions.

More complex architectures require additional analysis.

For example, a Residual Connection combines outputs from different computational paths through addition. Normalizing each individual weight matrix does not automatically guarantee that the complete residual network satisfies the 1-Lipschitz condition.

The network's connection structure must therefore be considered when using Spectral Normalization to enforce a global Lipschitz constraint.

#### Efficient Estimation Using Power Iteration

During training, weight matrices change repeatedly, so their largest singular values must also be recomputed or estimated.

Computing these values exactly can be expensive.

Spectral Normalization commonly uses **Power Iteration**, which repeatedly performs matrix-vector multiplications to approximate the direction of maximum amplification and its corresponding amplification factor.

Reusing the direction estimated during previous training steps allows the largest singular value to be estimated efficiently with relatively few iterations.

However, the estimated value may differ from the true largest singular value. Consequently, the Spectral Norm of the normalized matrix is not necessarily exactly 1 in practical implementations.

#### Benefits and Limitations of Spectral Normalization

Spectral Normalization can stabilize the learning signals transmitted to the Generator by suppressing excessive output sensitivity and gradient amplification in the Discriminator.

Its principal advantages are:

- It can be applied without changing the original adversarial objective.
- It does not require differentiation through multiple virtual optimization steps.
- Its additional computational cost is relatively small compared with Unrolled GAN.
- It provides a mechanism for controlling the Lipschitz constant of appropriately structured neural networks.

Nevertheless, controlling network sensitivity does not directly require the Generator to reproduce every mode of the real data distribution.

Spectral Normalization therefore does not guarantee generative diversity or training convergence.

### Comparing GAN Stabilization Techniques

Unrolled GAN, Wasserstein GAN, and Spectral Normalization intervene at different points in the adversarial learning process.

| Technique | Intervention target | Core mechanism | Main limitation |
|---|---|---|---|
| Unrolled GAN | Generator parameter updates | Differentiates through virtual Discriminator updates to anticipate the opponent's response. | Increased computational and memory requirements. |
| Wasserstein GAN | Adversarial objective | Uses a constrained Critic to approximate the Wasserstein Distance and improve gradient signals. | Requires sufficient Critic training and effective Lipschitz control. |
| Spectral Normalization | Neural network weight matrices | Controls maximum linear amplification using the largest singular value. | Approximation errors and architectural dependencies must be considered. |

These methods address three distinct sources of instability:

- Unrolled GAN addresses the Generator's tendency to exploit temporary weaknesses in its opponent.
- WGAN addresses limitations of the distribution discrepancy underlying the original adversarial objective.
- Spectral Normalization addresses excessive sensitivity and gradient amplification within the neural network.

Because their intervention targets differ, the methods are not necessarily mutually exclusive.

In particular, WGAN requires a Lipschitz-constrained Critic, while Spectral Normalization provides a mechanism for controlling neural network Lipschitz constants. The two techniques can therefore be combined.

When combining them, it remains necessary to verify how closely the actual network architecture and normalization procedure satisfy the function constraint required by the Wasserstein formulation.

### Evaluating the Effectiveness of Stabilization

A stable-looking training loss does not necessarily indicate successful generative modeling.

The Generator may produce realistic samples while systematically omitting important modes of the real data distribution. Similarly, reducing oscillations in the adversarial optimization process does not establish that the generated distribution has achieved sufficient diversity.

The effectiveness of stabilization should therefore be evaluated using metrics that account for both sample quality and distribution coverage, including:

- **Fréchet Inception Distance (FID)**
- **Generative Precision**
- **Generative Recall**

The central objective of GAN stabilization is not merely to reduce fluctuations in training losses. It is to improve the adversarial learning process so that the Generator can produce realistic samples while adequately representing the diversity of the target distribution.

Unrolled GAN, WGAN, and Spectral Normalization provide complementary mechanisms for pursuing this objective, but none independently guarantees convergence, complete mode coverage, or the elimination of Mode Collapse.`

---

<a id="section-6"></a>
## 6. Gan Variants Conditional Image Generation And Translation

GAN variants extend adversarial learning to address requirements beyond realistic image generation. Depending on the application, a generative model may need to infer latent representations of existing images, generate outputs under specified conditions, maintain structural consistency across distant image regions, or learn transformations without corresponding target images.

VAE-GAN, Conditional GAN, Self-Attention GAN (SAGAN), and CycleGAN address these requirements by extending different components of the GAN architecture, information flow, and training objective.

### Complementary Properties of VAE and GAN

An image contains many pixels, but its essential characteristics can often be represented using a relatively small number of variables. These are called **latent variables**, and the space they occupy is called the **latent space**.

Generating an image $x$ from a latent variable $z$ and inferring $z$ from an existing image $x$ are transformations in opposite directions. Variational Autoencoders (VAEs) and GANs differ in how they handle these transformations and evaluate generated images.

| Property | VAE | GAN |
|---|---|---|
| Latent representation | Infers a latent distribution through an Encoder | Does not include an Encoder in its basic architecture |
| Image generation | Samples latent variables and reconstructs images through a Decoder | Transforms latent variables into images through a Generator |
| Learning criterion | Probabilistic modeling and reconstruction | Adversarial discrimination |
| Probability density | Defines a probabilistic generative model | Implicitly models the data distribution through generated samples |
| Typical limitation | Pixel-based reconstruction may produce blurry details | Training instability and Mode Collapse |

A VAE defines the image generation process probabilistically. Its marginal likelihood $p(x)$ accounts for possible latent variables, although computing this likelihood exactly is generally difficult.

Under a fixed-variance Gaussian observation model, pixel-based reconstruction encourages the minimization of squared reconstruction errors. When several plausible reconstructions exist, producing an output close to their average can reduce this error. However, averaging may blur image boundaries and fine textures.

A GAN instead learns a Discriminator that distinguishes real images from generated images. The Generator is encouraged to reproduce realistic shapes and textures rather than simply match individual pixel values.

Combining these approaches allows a model to infer latent representations while using learned visual features to improve reconstruction quality.

### VAE-GAN: Combining Latent Inference and Adversarial Learning

VAE-GAN combines a VAE and a GAN by sharing the VAE Decoder and the GAN Generator as a single neural network.

#### Network Architecture

The architecture consists of three components:

- **Encoder:** Estimates the approximate posterior distribution $q(z\mid x)$ of latent variables given an input image $x$.
- **Decoder/Generator:** Transforms latent variables into images, supporting both reconstruction and new image generation.
- **Discriminator:** Distinguishes real images from generated images while learning intermediate representations of shapes, boundaries, and textures.

The shared Decoder/Generator receives latent variables through two different pathways.

For reconstruction, a latent variable is sampled from the approximate posterior:

```math
z_q\sim q(z\mid x),\qquad \hat{x}=G(z_q)
```

For new image generation, a latent variable is sampled independently from a predefined prior distribution:

```math
z_p\sim p(z),\qquad \tilde{x}=G(z_p)
```

Here, $G$ denotes the shared Decoder/Generator.

Both reconstructed images $\hat{x}$ and newly generated images $\tilde{x}$ contribute to adversarial training. However, reconstruction loss is calculated only for the posterior-based pathway because only that pathway has a corresponding original image.

VAE-GAN combines three learning objectives: prior regularization, feature-based reconstruction, and adversarial learning.

#### Prior Regularization

The Encoder should produce latent distributions that remain reasonably close to the predefined prior distribution, which is generally a standard Gaussian distribution.

Without this constraint, latent variables sampled directly from the prior may not correspond to useful image representations learned by the Encoder.

The discrepancy between the approximate posterior and the prior is measured using KL Divergence:

```math
\mathcal{L}_{\mathrm{prior}}
=
\mathbb{E}_{x\sim p_{\mathrm{data}}}
\left[
D_{\mathrm{KL}}\bigl(q(z\mid x)\parallel p(z)\bigr)
\right]
```

Here, $p_{\mathrm{data}}$ denotes the real image distribution, and $D_{\mathrm{KL}}$ measures the difference between the two probability distributions.

Minimizing this objective constrains the latent distributions inferred from individual images, making prior-based image generation more compatible with the learned latent space.

#### Feature-Based Reconstruction

Pixel-level similarity does not always correspond to perceptual similarity. A small change in an object's position can produce a large pixel-level error, while a blurred reconstruction can have relatively small pixel errors despite appearing visually unnatural.

VAE-GAN addresses this limitation by comparing intermediate features learned by the Discriminator.

Let $D_l(x)$ denote the feature representation extracted from the $l$-th layer of the Discriminator. Reconstruction quality is evaluated by comparing:

- $D_l(x)$: the feature representation of the original image.
- $D_l(G(z))$: the feature representation of the reconstructed image.

A probabilistic formulation models the original image features using a Gaussian distribution whose mean is the reconstructed image features:

```math
p(D_l(x)\mid z)
=
\mathcal{N}\left(
D_l(x);D_l(G(z)),\sigma^2I
\right)
```

Here, $\sigma^2$ is a fixed variance, and $I$ is the identity matrix.

The probability density increases as the original and reconstructed feature representations become closer.

The reconstruction objective is defined using Negative Log-Likelihood:

```math
\mathcal{L}_{\mathrm{rec}}
=
-\mathbb{E}_{x\sim p_{\mathrm{data}},\,z\sim q(z\mid x)}
\left[
\log p(D_l(x)\mid z)
\right]
```

Under the fixed-variance Gaussian assumption, this objective becomes:

```math
\mathcal{L}_{\mathrm{rec}}
=
\frac{1}{2\sigma^2}
\mathbb{E}_{x\sim p_{\mathrm{data}},\,z\sim q(z\mid x)}
\left[
\|D_l(x)-D_l(G(z))\|_2^2
\right]
+C
```

The constant $C$ does not depend on the Encoder or Generator parameters.

When the variance and Discriminator parameters are fixed, minimizing this loss is equivalent to minimizing the squared distance between the two feature vectors.

The Discriminator therefore serves as a learned visual evaluation function. VAE-GAN can use representations acquired through adversarial learning without requiring manually designed image features.

#### Adversarial Learning

The adversarial objective encourages both reconstructed images and prior-generated images to appear realistic.

Let $D(x)$ denote the probability assigned by the Discriminator to an image being real.

One formulation of the Discriminator loss is:

```math
\begin{aligned}
\mathcal{L}_D
={}&-\mathbb{E}_{x\sim p_{\mathrm{data}}}
[\log D(x)]\\
&-\mathbb{E}_{x\sim p_{\mathrm{data}},\,z_q\sim q(z\mid x)}
[\log(1-D(G(z_q)))]\\
&-\mathbb{E}_{z_p\sim p(z)}
[\log(1-D(G(z_p)))]
\end{aligned}
```

The Discriminator learns to distinguish real images from both types of generated images.

The Generator has the opposite objective. It attempts to increase the Discriminator's output for generated images.

The original minimax formulation minimizes $\log(1-D(G(z)))$. However, when the Discriminator can easily identify generated images during early training, the resulting Generator gradients may become weak.

A non-saturating adversarial loss provides an alternative:

```math
\begin{aligned}
\mathcal{L}_{\mathrm{adv}}^G
={}&-\mathbb{E}_{x\sim p_{\mathrm{data}},\,z_q\sim q(z\mid x)}
[\log D(G(z_q))]\\
&-\mathbb{E}_{z_p\sim p(z)}
[\log D(G(z_p))]
\end{aligned}
```

This objective directly encourages higher Discriminator scores for both reconstructed and newly generated images.

#### Separate Optimization Objectives

The Encoder, Decoder/Generator, and Discriminator perform different functions and therefore do not minimize identical objectives.

Let their respective parameters be $\theta_E$, $\theta_G$, and $\theta_D$.

One training configuration using the non-saturating loss is:

```math
\min_{\theta_E}
\left(
\mathcal{L}_{\mathrm{prior}}
+
\mathcal{L}_{\mathrm{rec}}
\right)
```

```math
\min_{\theta_G}
\left(
\alpha\mathcal{L}_{\mathrm{rec}}
+
\beta\mathcal{L}_{\mathrm{adv}}^G
\right)
```

```math
\min_{\theta_D}\mathcal{L}_D
```

The corresponding parameter updates have distinct roles:

- **Encoder optimization:** Prior regularization gradients reach the Encoder directly. Reconstruction gradients propagate through the Discriminator's feature extraction layers and the shared Decoder/Generator. The Reparameterization Trick makes latent sampling differentiable.
- **Decoder/Generator optimization:** Feature-based reconstruction and adversarial gradients propagate through the Discriminator. The positive coefficients $\alpha$ and $\beta$ control the relative importance of reconstruction accuracy and image realism.
- **Discriminator optimization:** The Discriminator is updated using real and generated images while the Encoder and Generator parameters remain fixed.

During Encoder and Generator updates, the Discriminator remains differentiable, but its own parameters are held fixed.

This architecture supports both latent representation learning and visually realistic reconstruction. Nevertheless, the reconstruction and adversarial objectives must be balanced carefully. Combining a VAE with a GAN does not automatically guarantee training stability or generation diversity.

### Conditional GAN: Controlling Image Generation

A basic GAN generates images from randomly sampled latent variables. Although its training data may contain several image categories, its basic architecture does not provide an explicit mechanism for selecting the desired category or attribute.

A **Conditional GAN (cGAN)** introduces a condition variable $y$ into both the Generator and Discriminator:

```math
G(z)\rightarrow G(z,y)
```

```math
D(x)\rightarrow D(x,y)
```

The condition may represent a class label, image attribute, text feature representation, or another image.

The Generator learns to produce images consistent with the condition, while the Discriminator evaluates whether the image-condition combination resembles combinations found in real data.

Providing the condition only to the Generator is insufficient. An unconditional Discriminator can evaluate image realism, but it cannot directly determine whether an image satisfies the requested condition. Consequently, adversarial training alone may not adequately prevent the Generator from ignoring the condition.

#### Separating Conditions from Latent Variation

Consider a dataset containing handwritten digits from 0 to 9.

If the condition $y$ is fixed to the digit 7, the Generator learns to produce images representing that digit. Changing the latent variable $z$ while keeping the condition fixed can produce different handwriting styles, stroke widths, and inclinations.

The two inputs therefore serve different purposes:

- The condition $y$ specifies the attribute that should remain consistent.
- The latent variable $z$ represents variation among possible outputs satisfying that condition.

The objective is to approximate the real conditional data distribution rather than merely the overall image distribution:

```math
p_G(x\mid y)\approx p_{\mathrm{data}}(x\mid y)
```

Here, $p_G(x\mid y)$ is the conditional distribution induced by the Generator, and $p_{\mathrm{data}}(x\mid y)$ is the corresponding real conditional distribution.

#### Conditional Adversarial Objective

Conditional adversarial training uses two types of image-condition combinations.

**Real combinations:** Sample an image $x$ and its corresponding condition $y$ from the joint data distribution $p_{\mathrm{data}}(x,y)$.

**Generated combinations:** Sample a condition $y$ from $p_{\mathrm{data}}(y)$ and independently sample a latent variable $z$ from the prior distribution $p_z$. Generate an image $G(z,y)$ and provide it to the Discriminator together with the same condition.

The conditional minimax objective is:

```math
\begin{aligned}
\min_G\max_D V(D,G)
={}&
\mathbb{E}_{(x,y)\sim p_{\mathrm{data}}(x,y)}
[\log D(x,y)]\\
&+
\mathbb{E}_{z\sim p_z,\,y\sim p_{\mathrm{data}}(y)}
[\log(1-D(G(z,y),y))]
\end{aligned}
```

The Discriminator maximizes this objective by assigning high probabilities to real image-condition combinations and low probabilities to generated combinations.

The Generator minimizes the second term to make generated combinations indistinguishable from real ones. The first term does not depend on the Generator output and therefore does not contribute to its gradient.

#### Limitations of Conditional Generation

Conditional generation provides explicit control over output characteristics, but it introduces additional requirements:

- Training data must contain sufficient information about the relationship between images and conditions.
- Conditions with insufficient training samples may produce lower-quality images.
- The Generator may satisfy the condition while failing to use the latent variable effectively.
- Conditional control does not guarantee diversity among outputs generated under the same condition.

A successful conditional model must learn both condition-dependent characteristics and meaningful variation within each condition.

### SAGAN: Learning Global Image Structure with Self-Attention

Realistic image generation requires more than accurate local textures. Distant image regions must also exhibit consistent structural relationships.

For example, when generating an animal's face, the eyes and ears may individually appear realistic while their relative positions and orientations make the overall face unnatural.

Convolutional Neural Networks primarily combine information from neighboring regions. Stacking convolutional layers increases the receptive field, but interactions between distant spatial positions generally require information to propagate through multiple layers.

**Self-Attention Generative Adversarial Network (SAGAN)** introduces Self-Attention to enable direct information exchange between spatial positions in feature maps.

#### Spatial Feature Representations

An intermediate CNN feature map consists of feature vectors arranged across spatial positions. Each vector represents information extracted from an image region and does not necessarily correspond to a single original pixel.

Self-Attention applies learnable linear transformations to these feature vectors to produce three representations:

- **Query:** Represents what information the current position needs to reference.
- **Key:** Represents the characteristics of a reference position in a form that can be compared with the Query.
- **Value:** Contains the feature information that will be transferred according to the computed attention weights.

The Query at one position is compared with the Keys at all reference positions. The resulting relevance scores determine how strongly each position contributes to the updated feature representation.

#### Attention Weights and Feature Aggregation

Let $N$ denote the number of spatial positions in a feature map.

For position $i$, the relevance of position $j$ is calculated using the dot product between Query $q_i$ and Key $k_j$. Softmax converts these scores into normalized attention weights:

```math
a_{ij}
=
\frac{\exp(q_i^Tk_j)}
{\sum_{t=1}^{N}\exp(q_i^Tk_t)}
```

For each Query position, the attention weights across all reference positions sum to one.

The attention output is obtained by aggregating the Value vectors according to these weights:

```math
o_i
=
W_o\left(
\sum_{j=1}^{N}a_{ij}v_j
\right)
```

The notation has the following meaning:

| Symbol | Meaning |
|---|---|
| $q_i$ | Query at position $i$ |
| $k_j$ | Key at position $j$ |
| $v_j$ | Value at position $j$ |
| $a_{ij}$ | Attention weight assigned by position $i$ to position $j$ |
| $W_o$ | Learnable output projection matrix |
| $o_i$ | Projected attention output at position $i$ |

The output projection maps the aggregated information to the same feature dimension as the original representation.

Unlike information propagation through successive convolutional layers, this mechanism allows distant positions to interact directly.

#### Residual Integration of Attention

Information obtained from other positions does not need to replace the features already learned by convolutional layers.

SAGAN uses a Residual Connection to combine the original feature with the attention output:

```math
y_i=x_i+\gamma o_i
```

Here, $x_i$ is the original feature, $y_i$ is the updated feature, and $\gamma$ is a learnable scalar controlling the contribution of attention.

When $\gamma$ is initialized to zero, the original feature passes through unchanged at the beginning of training. As training progresses, the model learns how strongly attention-based information should influence its representations.

#### Attention in the Generator and Discriminator

SAGAN applies Self-Attention to both adversarial networks.

In the Generator, attention helps produce structurally consistent relationships between image regions. In the Discriminator, it helps evaluate whether relationships between distant regions appear natural, rather than evaluating only local realism.

SAGAN also incorporates several architectural and training techniques:

- **Deep Convolutional Architecture:** Learns hierarchical representations ranging from local textures to complex shapes.
- **Conditional Generation:** Uses class information to generate images belonging to desired categories.
- **Spectral Normalization:** Normalizes weight matrices using their largest singular values to reduce excessive amplification of features and gradients. It is applied to both the Generator and Discriminator.
- **Two-Time-Scale Update Rule (TTUR):** Uses different learning rates for the Generator and Discriminator to control their respective parameter update rates.

These techniques complement Self-Attention by supporting image representation learning and adversarial optimization.

#### Computational Limitations

Full spatial Self-Attention constructs an attention matrix of size $N\times N$ for a feature map containing $N$ spatial positions.

When the feature dimension remains fixed, both attention computation and memory requirements for the attention matrix grow quadratically with the number of spatial positions.

Consequently, high-resolution image generation requires careful selection of the layers and feature map resolutions at which Self-Attention is applied.

### Paired and Unpaired Image-to-Image Translation

Image-to-Image Translation transforms an input image into an image with different characteristics while retaining relevant information from the original input.

Representative tasks include:

- Converting grayscale images into color images.
- Transforming sketches into photographs.
- Changing summer landscapes into winter landscapes.

Unlike generation from random latent variables, image translation must learn which input characteristics should be preserved and which should be modified.

A **domain** is a collection of data sharing particular characteristics. For example, grayscale and color images may form separate domains, as may summer and winter photographs.

Let $X$ and $Y$ denote two image domains.

Image translation methods can be divided into paired and unpaired approaches according to the availability of corresponding target images.

#### Paired Image-to-Image Translation

In paired translation, every training input has a corresponding target image.

For example, a grayscale photograph may be paired with a color photograph of the same scene.

A paired dataset containing $N$ examples is represented as:

```math
\mathcal{D}_{\mathrm{paired}}
=
\{(x_i,y_i)\}_{i=1}^{N}
```

Here, $x_i$ belongs to domain $X$, and its corresponding target $y_i$ belongs to domain $Y$.

Because the correct target image is available, the Generator output can be compared directly with that target to calculate a reconstruction error.

**pix2pix** is a representative paired translation model. It combines a Conditional GAN, in which the input image acts as the condition, with a reconstruction loss comparing the generated output against the corresponding target image.

#### Unpaired Image-to-Image Translation

In unpaired translation, images from the two domains are collected independently.

For example, summer and winter photographs may depict different locations, with no known correspondence between individual images.

The two datasets are represented as:

```math
\mathcal{D}_X=\{x_i\}_{i=1}^{N},\qquad x_i\in X
```

```math
\mathcal{D}_Y=\{y_j\}_{j=1}^{M},\qquad y_j\in Y
```

The dataset sizes $N$ and $M$ do not need to be equal.

Because no corresponding target image exists for an individual input, direct reconstruction error against the desired translated image cannot be calculated.

| Property | Paired Translation | Unpaired Translation |
|---|---|---|
| Image correspondence | Known | Unknown |
| Training data | Corresponding input-target pairs | Independently collected domain datasets |
| Direct target reconstruction loss | Available | Unavailable |
| Representative model | pix2pix | CycleGAN |

#### Why Adversarial Learning Alone Is Insufficient

In unpaired translation, an adversarial objective encourages the Generator to produce realistic images belonging to the target domain.

However, a Discriminator evaluating only target-domain realism cannot determine whether the generated image preserves the content of its particular input.

For example, a Generator could transform a summer landscape into a realistic winter landscape depicting an entirely different location. The Discriminator may accept the output because it resembles a genuine winter photograph.

The learning objective must therefore constrain the relationship between input and output in addition to matching the target-domain distribution.

### CycleGAN: Bidirectional Image Translation

CycleGAN learns transformations between two domains without requiring paired training images.

Its central idea is to learn both the forward transformation and the reverse transformation. If an image can be translated into another domain and subsequently reconstructed, the translation is encouraged to preserve information about the original input.

#### Two Generators and Two Discriminators

CycleGAN contains four neural networks:

- **Generator $G$:** Translates images from domain $X$ to domain $Y$.
- **Generator $F$:** Translates images from domain $Y$ to domain $X$.
- **Discriminator $D_Y$:** Distinguishes real images from domain $Y$ and images generated by $G$.
- **Discriminator $D_X$:** Distinguishes real images from domain $X$ and images generated by $F$.

The two transformation functions are:

```math
G:X\rightarrow Y
```

```math
F:Y\rightarrow X
```

For summer-to-winter translation, $G$ changes summer images into winter images, while $F$ performs the reverse transformation.

#### Cycle Consistency

Given an image $x$ from domain $X$, the Generator $G$ first produces a translated image $G(x)$. The reverse Generator $F$ then attempts to reconstruct the original image.

```math
x\xrightarrow{G}G(x)\xrightarrow{F}F(G(x))\approx x
```

The same procedure is applied in the opposite direction:

```math
y\xrightarrow{F}F(y)\xrightarrow{G}G(F(y))\approx y
```

This requirement is called **Cycle Consistency**.

The important distinction is that the reconstruction target is the original input image, not an unavailable paired target image from the other domain.

Consequently, CycleGAN can construct a reconstruction-based training signal even when the datasets have no known image-level correspondence.

### Cycle Consistency Loss and the Complete CycleGAN Objective

CycleGAN combines bidirectional adversarial learning with a reconstruction constraint derived from round-trip transformations.

#### Cycle Consistency Loss

Cycle Consistency Loss measures the difference between the original image and the image obtained after applying both transformations.

CycleGAN generally uses the L1 Norm, which sums absolute pixel-level differences:

```math
\begin{aligned}
\mathcal{L}_{\mathrm{cyc}}(G,F)
={}&
\mathbb{E}_{x\sim p_X}
\left[
\|F(G(x))-x\|_1
\right]\\
&+
\mathbb{E}_{y\sim p_Y}
\left[
\|G(F(y))-y\|_1
\right]
\end{aligned}
```

Here, $p_X$ and $p_Y$ denote the real data distributions of domains $X$ and $Y$.

The first term measures the expected reconstruction error for cycles beginning in domain $X$. The second measures the corresponding error for cycles beginning in domain $Y$.

Minimizing both terms encourages the preservation of input information in both transformation directions.

Suppose $G$ maps several distinct summer landscapes to the same winter image. The reverse Generator $F$ would receive identical inputs and would therefore be unable to reconstruct each distinct original landscape accurately.

The resulting reconstruction errors increase the cycle consistency loss. This provides a learning signal against transformations that discard distinctions between different inputs.

However, cycle consistency alone is insufficient. If both Generators behave as identity functions, the round-trip reconstruction error can be zero even though no meaningful domain translation occurs.

Adversarial learning is therefore necessary to ensure that translated images acquire the characteristics of their target domains.

#### Adversarial Objective for Each Direction

For the transformation from domain $X$ to domain $Y$, the adversarial objective is:

```math
\begin{aligned}
\mathcal{L}_{\mathrm{GAN}}(G,D_Y,X,Y)
={}&
\mathbb{E}_{y\sim p_Y}
[\log D_Y(y)]\\
&+
\mathbb{E}_{x\sim p_X}
[\log(1-D_Y(G(x)))]
\end{aligned}
```

This objective encourages the outputs of $G$ to resemble real images from domain $Y$.

For the reverse transformation, the corresponding objective is:

```math
\begin{aligned}
\mathcal{L}_{\mathrm{GAN}}(F,D_X,Y,X)
={}&
\mathbb{E}_{x\sim p_X}
[\log D_X(x)]\\
&+
\mathbb{E}_{y\sim p_Y}
[\log(1-D_X(F(y)))]
\end{aligned}
```

This objective encourages the outputs of $F$ to resemble real images from domain $X$.

Each adversarial objective evaluates realism in its respective target domain.

#### Combined Optimization Objective

Combining the two adversarial objectives with the cycle consistency loss gives the basic CycleGAN objective:

```math
\begin{aligned}
\mathcal{L}(G,F,D_X,D_Y)
={}&
\mathcal{L}_{\mathrm{GAN}}(G,D_Y,X,Y)\\
&+
\mathcal{L}_{\mathrm{GAN}}(F,D_X,Y,X)\\
&+
\lambda\mathcal{L}_{\mathrm{cyc}}(G,F)
\end{aligned}
```

The corresponding minimax optimization is:

```math
(G^*,F^*)
=
\arg\min_{G,F}
\max_{D_X,D_Y}
\mathcal{L}(G,F,D_X,D_Y)
```

The Discriminators maximize the adversarial objectives to distinguish real images from generated images in their respective domains.

The Generators minimize the adversarial objectives while simultaneously reducing cycle reconstruction errors.

Because the cycle consistency loss does not depend on the Discriminator outputs, it directly affects only the optimization of the two Generators.

In practical CycleGAN training, Least Squares GAN losses are used instead of the logarithmic adversarial objectives to improve training stability.

#### Balancing Realism and Information Preservation

The positive hyperparameter $\lambda$ determines the relative importance of cycle consistency and adversarial learning.

- **If $\lambda$ is too small:** Generated images may exhibit realistic target-domain characteristics while failing to preserve the structure and content of the input.
- **If $\lambda$ is too large:** The Generators may prioritize easily reversible transformations and fail to introduce sufficient target-domain changes.

Effective translation requires a balance between these two objectives.

Adversarial learning determines whether the translated image resembles the target domain, while cycle consistency constrains how much input information can be discarded.

#### Limitations of Cycle Consistency

Cycle consistency restricts the relationship between input and output, but it does not guarantee semantically correct translation.

Several limitations remain:

- Different transformation functions may satisfy the same target-domain distribution and achieve similar cycle reconstruction errors.
- A Generator may retain original information in forms that are difficult for humans to perceive and use that information during reverse reconstruction.
- Tasks requiring substantial structural changes may conflict with the requirement to reconstruct the original input.
- Transformations that must irreversibly remove information may be incompatible with strong cycle consistency constraints.

CycleGAN is therefore particularly useful when corresponding training images are difficult to obtain and the desired transformation should preserve substantial information about the original image.

Representative applications include seasonal landscape translation, horse-to-zebra appearance translation, and photograph-to-painting style translation.

Although training requires all four networks, inference requires only the Generator corresponding to the desired translation direction.

### Comparing GAN Variants and Selecting an Architecture

The four GAN variants share adversarial learning as their foundation, but each extends a different capability.

| Model | Primary Objective | Core Extension | Main Limitation |
|---|---|---|---|
| VAE-GAN | Latent inference and realistic reconstruction | Encoder, shared Decoder/Generator, feature-based reconstruction | Balancing reconstruction and adversarial objectives |
| Conditional GAN | Generation under specified conditions | Condition information supplied to both adversarial networks | Insufficient condition-specific data or limited within-condition diversity |
| SAGAN | Globally consistent image structure | Self-Attention and Residual Connections | Quadratic spatial attention cost |
| CycleGAN | Translation without paired training images | Bidirectional transformations and Cycle Consistency Loss | No guarantee of semantically correct translation |

These extensions are not mutually exclusive.

SAGAN already combines conditional generation with Self-Attention, and Self-Attention can also be incorporated into CycleGAN Generators.

However, combining additional mechanisms increases computational costs and the difficulty of balancing training objectives.

Architecture selection should therefore be driven by the required functionality and available training data:

- Choose **VAE-GAN** when existing images must be mapped into latent representations and reconstructed realistically.
- Choose **Conditional GAN** when users or downstream systems must explicitly control generated image characteristics.
- Choose **SAGAN** when relationships between distant image regions are important to overall structural consistency.
- Choose **CycleGAN** when image translation must be learned from independently collected domain datasets.

The central distinction is not simply which model produces more realistic images. It is which architectural extension and learning constraint address the specific generation or translation problem.`

---

<a id="section-7"></a>
## 7. High Resolution Image Generation And Style Control

High-resolution image generation involves two distinct challenges: learning realistic visual features at multiple spatial scales and controlling the attributes of generated images. ProGAN addresses the first challenge through progressive resolution growth. Neural Style Transfer and Adaptive Instance Normalization (AdaIN) provide mechanisms for separating and manipulating content and style within neural feature representations. StyleGAN combines these principles to generate high-resolution images with improved control over visual attributes.

### ProGAN: Progressive Growing of GANs

Generating a high-resolution image requires learning both global structures and fine-grained details. A 4×4 facial image can represent only a rough facial structure and color distribution, whereas a 1024×1024 image must capture detailed facial contours, individual strands of hair, and subtle skin textures.

Learning all these features simultaneously increases computational costs and makes adversarial training more difficult.

ProGAN (Progressive Growing of GANs, 2017) addresses this problem by progressively increasing the resolution of both the generator and the discriminator during training.

#### Progressive resolution growth

The training procedure consists of several stages:

1. **Initial training:** The generator produces 4×4 images, while real training images are downsampled to the same resolution before entering the discriminator.
2. **Generator expansion:** Upsampling and convolutional layers are introduced to generate higher-resolution images using previously learned structures.
3. **Discriminator expansion:** Convolutional layers and downsampling operations are added to process higher-resolution inputs before passing their features to existing layers.
4. **Repeated expansion:** Both networks progressively grow through resolutions such as 8×8, 16×16, and 32×32 until reaching 1024×1024.

Previously trained layers remain trainable throughout this process. Their parameters are updated together with those of newly introduced layers.

#### Fade-in transition

Newly introduced layers initially contain insufficiently trained parameters. Connecting them directly to the existing networks can abruptly change generated images and discriminator responses.

ProGAN reduces this disruption through a gradual transition called **fade-in**.

Let $I_{\mathrm{old}}$ denote the upsampled output of the existing generator path and $I_{\mathrm{new}}$ denote the output produced through the newly introduced layers.

The transition is expressed as:

```math
I_{\alpha}=(1-\alpha)I_{\mathrm{old}}+\alpha I_{\mathrm{new}},\qquad 0\leq\alpha\leq1
```

The parameter $\alpha$ determines the contribution of the new path:

- $\alpha=0$: Only the existing generation path contributes.
- $\alpha=0.5$: Both paths contribute equally.
- $\alpha=1$: Only the new generation path contributes.

The discriminator uses the same principle to blend features obtained from its existing input-processing path and its newly introduced high-resolution path.

Once the transition is complete, training continues with the expanded architecture.

#### Advantages and limitations

Progressive growing improves computational efficiency by performing a substantial portion of training at relatively inexpensive low resolutions. It also improves training stability by allowing the networks to learn global structures before developing fine-grained representations.

However, generating realistic high-resolution images does not automatically provide independent control over attributes such as facial pose, hair color, or facial shape.

Attribute control requires additional mechanisms for manipulating internal feature representations.

### Neural Style Transfer: Separating Content and Style

A photograph and an oil painting of the same landscape may depict identical objects and spatial arrangements while differing substantially in color, texture, and visual appearance.

These characteristics can be divided into two conceptual components:

- **Content:** What is represented in an image, including object shapes and spatial arrangements.
- **Style:** How that content is visually represented, including colors, textures, and recurring visual patterns.

Neural Style Transfer combines the content of one image with the style of another using intermediate representations extracted by a Convolutional Neural Network (CNN).

#### Feature maps and spatial information

A CNN extracts visual features such as edges, color transitions, and textures. Its intermediate feature maps contain multiple channels, each representing spatial responses to particular visual patterns.

For content preservation, the spatial locations of these responses are important. Moving features associated with a building to another location, for example, changes the structure of the image.

For style representation, the overall strength and co-occurrence of feature responses may be more important than their exact spatial locations.

This distinction motivates different mathematical representations for content and style.

#### Gram Matrix

The Neural Style Transfer method introduced by Gatys et al. in 2016 uses a Gram Matrix to represent relationships between feature channels.

Let $F$ denote a feature matrix extracted from a CNN layer, where each row corresponds to a feature channel and each column corresponds to a spatial location.

The Gram Matrix is defined as:

```math
\Gamma_{ij}(F)=\sum_{k=1}^{M}F_{ik}F_{jk}
```

Here:

- $i$ and $j$ identify feature channels.
- $k$ identifies a spatial location.
- $M$ is the total number of spatial locations.
- $\Gamma_{ij}(F)$ measures the inner product between two feature channels.

When two channels frequently exhibit strong activations at the same spatial locations, their corresponding Gram Matrix entry can become large.

Because the products are summed across spatial locations, the Gram Matrix represents global relationships between feature channels rather than the precise locations of individual features.

Unlike a covariance matrix, the Gram Matrix is computed without subtracting channel means.

#### Content Loss

Let $c$ be the content image, $s$ the style image, and $I$ the image being optimized.

Content Loss measures differences between corresponding feature values at corresponding spatial locations.

```math
\mathcal{L}_c(I,c)=\frac{1}{2}\left\|F^{(l_c)}(I)-F^{(l_c)}(c)\right\|_F^2
```

Here, $F^{(l)}$ represents the feature matrix extracted from CNN layer $l$, and $l_c$ identifies the layer used for content comparison.

The squared Frobenius norm, $\|\cdot\|_F^2$, sums the squared differences across all matrix entries.

A smaller Content Loss indicates that the generated image and the content image have more similar spatial feature representations at the selected layer.

#### Style Loss

Style Loss compares Gram Matrices instead of directly comparing spatial feature maps.

Using multiple CNN layers allows the loss to capture visual patterns and textures at different spatial scales.

When the generated image and the style image have matching spatial dimensions, Style Loss can be expressed as:

```math
\mathcal{L}_s(I,s)=\sum_{l\in\mathcal{S}}\frac{\omega_l}{4C_l^2M_l^2}\left\|\Gamma(F^{(l)}(I))-\Gamma(F^{(l)}(s))\right\|_F^2
```

The notation represents:

- $\mathcal{S}$: The set of layers used for style comparison.
- $C_l$: The number of feature channels at layer $l$.
- $M_l$: The number of spatial locations at layer $l$.
- $\omega_l$: The relative importance assigned to layer $l$.

The normalization factor reduces differences in loss magnitude caused by different feature map sizes.

#### Image optimization

Minimizing Content Loss alone may preserve the original structure without sufficiently reproducing the desired style. Minimizing Style Loss alone may alter the original spatial structure.

The resulting image is therefore obtained by minimizing a weighted combination of both losses:

```math
I^{*}=\arg\min_I\left[\lambda_c\mathcal{L}_c(I,c)+\lambda_s\mathcal{L}_s(I,s)\right]
```

The weights $\lambda_c$ and $\lambda_s$ determine the relative importance of content preservation and style reproduction.

During optimization, the CNN parameters remain fixed. Instead, the pixel values of $I$ are repeatedly updated to reduce the combined loss.

This approach requires iterative optimization for each new combination of content and style images. Directly transforming feature statistics and learning to reconstruct images from those transformed features provides a more efficient alternative.

### Adaptive Instance Normalization (AdaIN)

Adaptive Instance Normalization transforms the channel-wise statistics of content features to match those of style features.

Rather than explicitly moving features between spatial locations, AdaIN modifies their activation values.

#### Channel-wise feature statistics

Consider a content feature map $x$ and a style feature map $y$.

The mean activation of channel $c$ in $x$ is:

```math
\mu_c(x)=\frac{1}{HW}\sum_{h=1}^{H}\sum_{w=1}^{W}x_{c,h,w}
```

Here, $H$ and $W$ are the height and width of the feature map, while $h$ and $w$ identify spatial locations.

The corresponding standard deviation is computed as:

```math
\sigma_c(x)=\sqrt{\frac{1}{HW}\sum_{h=1}^{H}\sum_{w=1}^{W}(x_{c,h,w}-\mu_c(x))^2+\epsilon}
```

The small positive constant $\epsilon$ prevents division by zero during subsequent normalization when feature variance is zero or extremely small.

The same statistics are computed for the style feature map $y$.

Channel-wise means describe the overall activation levels of visual features, while standard deviations describe how strongly those activations vary across spatial locations.

#### Instance Normalization

Instance Normalization normalizes each feature channel independently for an individual image.

Subtracting the channel mean centers its activations around zero. Dividing by the standard deviation brings channels with sufficiently large variance to approximately unit standard deviation.

Instance Normalization can additionally apply learnable scaling and shifting parameters:

```math
\operatorname{IN}(x)=\gamma\odot\frac{x-\mu(x)}{\sigma(x)}+\beta
```

Here:

- $\mu(x)$ and $\sigma(x)$ represent channel-wise means and standard deviations.
- $\gamma$ is a learnable channel-wise scaling parameter.
- $\beta$ is a learnable channel-wise shifting parameter.
- $\odot$ denotes channel-wise multiplication.

Each channel's statistics and parameters are applied uniformly across its spatial locations.

When the affine parameters are used, they generally remain fixed across different input images after training.

#### Adaptive Instance Normalization

AdaIN replaces the fixed affine parameters with statistics computed from the current style features.

```math
\operatorname{AdaIN}(x,y)=\sigma(y)\odot\frac{x-\mu(x)}{\sigma(x)}+\mu(y)
```

The transformation consists of three operations:

1. Normalize the content features using their own means and standard deviations.
2. Scale the normalized features using the style features' standard deviations.
3. Shift the resulting features using the style features' means.

The AdaIN operation itself requires no separately learned scaling or shifting parameters. These values are obtained directly from the supplied style features.

Changing the style image therefore changes the transformation applied to the content features.

The resulting channel-wise means match those of the style features. Their standard deviations also match when the content variance is nonzero and the effect of $\epsilon$ is negligible.

#### Numerical example

Consider a single content feature channel with values $[2,4,6]$ and a corresponding style feature channel with values $[18,10,14]$.

Ignoring $\epsilon$, their statistics are:

| Statistic | Content features | Style features |
|---|---:|---:|
| Mean | 4 | 14 |
| Standard deviation | 1.633 | 3.266 |

The transformation proceeds as follows:

| Operation | Result |
|---|---|
| Subtract content mean | $[-2,0,2]$ |
| Divide by content standard deviation | $[-1.225,0,1.225]$ |
| Multiply by style standard deviation | $[-4,0,4]$ |
| Add style mean | $[10,14,18]$ |

Because the style standard deviation is exactly twice the content standard deviation, the complete operation can also be expressed as:

```math
\operatorname{AdaIN}([2,4,6],[18,10,14])=2([2,4,6]-4)+14=[10,14,18]
```

The transformed features have the same mean and standard deviation as the style features, but their spatial arrangement differs.

The first spatial location originally contains the smallest activation and continues to contain the smallest activation after transformation. Applying the same positive scaling factor and shift across a channel preserves the relative ordering of its activations.

#### Limitations of statistical alignment

AdaIN does not guarantee complete separation of content and style.

If all content activations in a channel are identical, subtracting their mean produces zeros at every spatial location. Multiplying these values by the style standard deviation cannot introduce spatial variation.

Furthermore, channel-wise means and standard deviations do not describe every relationship between feature channels. Modifying activation values can also affect information associated with image content.

AdaIN therefore provides a useful mechanism for style manipulation without guaranteeing perfect content preservation.

### AdaIN-Based Style Transfer Networks

AdaIN produces transformed feature maps rather than directly viewable images.

A complete style transfer system requires an encoder to extract features from images and a decoder to reconstruct images from transformed features.

The AdaIN-based style transfer architecture introduced by Huang and Belongie in 2017 uses a pretrained VGG-19 network up to its `relu4_1` layer as the encoder.

Both content and style images pass through the same encoder, ensuring that their corresponding channels represent the same types of visual features.

#### Encoder, AdaIN, and decoder

Let $f$ denote the encoder and $g$ denote the decoder.

Given a content image $c$ and a style image $s$, the target feature representation is:

```math
t=\operatorname{AdaIN}(f(c),f(s))
```

The decoder reconstructs the stylized image from this target representation:

```math
T(c,s)=g(t)
```

The complete processing flow is:

```text
Content image ──> Encoder ──> Content features ──┐
├──> AdaIN ──> Decoder ──> Stylized image
Style image ────> Encoder ──> Style features ───┘
```

The decoder is designed without Instance Normalization or Batch Normalization. Applying these operations inside the decoder could modify the feature statistics introduced by AdaIN, making input-dependent style information more difficult to preserve.

#### Decoder training

The decoder must learn to reconstruct pixel-based images from transformed feature representations.

During training, the reconstructed image is passed back through the VGG encoder. Its extracted features are compared with both the target feature representation and the original style image.

The encoder remains fixed, while only the decoder parameters are updated.

**Content Loss**

The Content Loss compares reconstructed features with the AdaIN target representation:

```math
\mathcal{L}_c=\left\|f(g(t))-t\right\|_2
```

The Euclidean norm, $\|\cdot\|_2$, measures the square root of the sum of squared feature differences.

The target is $t$, rather than the original content representation $f(c)$, because $t$ already incorporates the desired style statistics.

Training the decoder to reproduce $f(c)$ directly could encourage it to reverse the statistical transformation introduced by AdaIN.

**Style Loss**

Style Loss compares the channel-wise means and standard deviations of the reconstructed image with those of the style image across multiple VGG layers.

```math
\mathcal{L}_s=\sum_{l\in\mathcal{S}}\left(\left\|\mu(f_l(g(t)))-\mu(f_l(s))\right\|_2+\left\|\sigma(f_l(g(t)))-\sigma(f_l(s))\right\|_2\right)
```

Here, $f_l$ denotes the features extracted from the selected VGG layer $l$, and $\mathcal{S}$ is the set of layers used for style comparison.

Unlike the original Neural Style Transfer method, this loss directly compares channel-wise statistics instead of Gram Matrices.

**Combined training objective**

The decoder minimizes the combined objective:

```math
\mathcal{L}=\mathcal{L}_c+\lambda\mathcal{L}_s
```

The parameter $\lambda$ controls the relative importance of style reproduction.

Training uses diverse combinations of content and style images so that the decoder learns to reconstruct images from different transformed feature representations.

#### Feed-forward inference

After training, stylizing a new image requires only a forward pass through the encoder, AdaIN operation, and decoder.

Neither iterative pixel optimization nor additional decoder parameter updates are required.

The trained network can also process style images that were not encountered during training. Depending on the execution environment, this architecture can support real-time style transfer.

The important conceptual transition is that style can be controlled through internal feature representations rather than repeated optimization of image pixels.

StyleGAN extends this principle from transforming existing images to controlling the synthesis of entirely new images.

### StyleGAN: A Style-Based Generator Architecture

A conventional GAN generates images from a sampled latent vector. Although this vector can encode information about facial shape, pose, color, and texture, these attributes are not necessarily represented independently.

Changing the latent vector to modify facial pose may unintentionally change hair color or facial shape. This coupling between attributes is known as **entanglement**.

The original StyleGAN, introduced in 2019 and commonly called StyleGAN1, separates latent vector processing from image synthesis.

Building on the progressive resolution growth architecture of ProGAN, it introduces three important mechanisms:

- A mapping network that transforms the input latent representation.
- Layer-specific style modulation using AdaIN.
- Independent noise inputs for stochastic visual details.

#### Mapping Network and intermediate latent space

The input latent vector $z$ is sampled from a predefined probability distribution. The space containing these input vectors is denoted by $Z$.

StyleGAN transforms $z$ into an intermediate latent vector $w$ using a mapping network:

```math
z\sim p_z(z),\qquad w=f_{\mathrm{map}}(z)
```

Here, $p_z$ is the input sampling distribution, and $f_{\mathrm{map}}$ represents the complete mapping transformation, including input normalization.

The mapping network consists of eight fully connected layers with nonlinear activation functions.

The transformed vectors belong to an intermediate latent space denoted by $W$.

Because the distribution of $w$ is determined by a learned transformation, it does not need to preserve the shape of the original input distribution.

This flexibility can help reduce entanglement between visual attributes.

#### Synthesis Network and learned constant input

The synthesis network progressively constructs an image from low-resolution feature maps.

Unlike ProGAN, which uses a fully connected layer to transform the input latent vector into an initial feature map, StyleGAN1 begins with a learned constant tensor of size 4×4×512.

This tensor contains:

- A spatial resolution of 4×4.
- 512 feature channels.
- Values optimized during training.

After training, the same constant tensor is used for every generated image.

Image-specific information enters the synthesis network through the intermediate latent vector $w$ and layer-specific noise inputs.

The latent representation therefore controls how features evolve throughout synthesis rather than directly constructing the initial feature map.

#### Layer-specific affine transformations

Different synthesis layers have different numbers of channels and different roles in image generation.

Consequently, the intermediate latent vector $w$ must be transformed into parameters appropriate for each layer.

StyleGAN uses a learned affine transformation:

```math
(s_l,b_l)=A_l(w)=M_lw+d_l
```

Here:

- $A_l$ is the affine transformation associated with synthesis layer $l$.
- $M_l$ is a learnable weight matrix.
- $d_l$ is a learnable bias vector.
- $s_l$ contains channel-wise scaling parameters.
- $b_l$ contains channel-wise shifting parameters.

Each synthesis layer has its own affine transformation. Even when the same $w$ is supplied to every layer, the resulting style parameters can differ.

#### AdaIN-based style modulation

Let $u_l$ denote the feature map to be modulated at synthesis layer $l$.

StyleGAN1 applies its layer-specific style parameters using an AdaIN-based operation:

```math
\operatorname{AdaIN}(u_l;s_l,b_l)=s_l\odot\frac{u_l-\mu(u_l)}{\sigma(u_l)}+b_l
```

This operation normalizes the feature channels and then applies scaling and shifting parameters derived from the intermediate latent representation.

There is an important distinction between AdaIN in image style transfer and AdaIN in StyleGAN:

| Property | AdaIN-based style transfer | StyleGAN1 |
|---|---|---|
| Style source | External style image | Intermediate latent vector |
| Scaling parameter | Style feature standard deviation | Learned affine transformation output |
| Shifting parameter | Style feature mean | Learned affine transformation output |
| Purpose | Transform existing image features | Control features during image synthesis |

In conventional AdaIN, the scaling parameter is a standard deviation and is therefore nonnegative.

In StyleGAN, $s_l$ is a learned scaling parameter that can also be negative. If a normalized feature channel has unit standard deviation, its standard deviation after modulation corresponds to the absolute value of its scaling parameter.

StyleGAN thus learns how latent representations should influence the statistical properties of individual synthesis layers.

#### Noise Injection

Not every visual detail needs to be controlled through the latent vector.

Facial pose and overall facial structure are important image attributes, whereas the exact positions of individual hairs or small skin features can be treated as stochastic variations.

StyleGAN introduces independent noise maps into its synthesis layers to represent such details.

Each layer receives a noise map with the same spatial dimensions as its feature map. All channels within that layer share the noise map, but each channel has its own learned scaling weight.

Noise injection is expressed as:

```math
v'_{l,c,h,w}=v_{l,c,h,w}+\beta_{l,c}n_{l,h,w}
```

The notation represents:

- $l$: Synthesis layer.
- $c$: Feature channel.
- $h,w$: Spatial coordinates.
- $v_{l,c,h,w}$: Feature activation before noise injection.
- $v'_{l,c,h,w}$: Feature activation after noise injection.
- $n_{l,h,w}$: Noise value at a spatial location.
- $\beta_{l,c}$: Learnable noise scaling weight for the channel.

When $\beta_{l,c}=0$, noise is not directly added to that channel.

Noise values are independently sampled from a standard normal distribution:

```math
n_{l,h,w}\overset{\mathrm{i.i.d.}}{\sim}\mathcal{N}(0,1)
```

The notation i.i.d. means independently and identically distributed. Each spatial noise value is independent of the others and follows the same distribution with zero mean and unit variance.

Different synthesis layers receive independent noise maps.

#### Synthesis layer processing

A typical StyleGAN1 synthesis layer processes features in the following order:

```text
Input feature map
|
Upsampling, when increasing resolution
|
Convolution
|
Noise injection
|
Bias and activation function
|
AdaIN using layer-specific style parameters
|
Output feature map
```

At the initial synthesis stage, noise is added to the learned constant tensor rather than to the output of a convolution.

The architecture therefore provides two separate information paths:

- The intermediate latent representation controls layer-specific styles.
- Independent noise inputs introduce stochastic variations.

Holding $w$ fixed while changing the noise inputs can preserve the overall facial structure and identity while varying individual hair positions or small skin features.

The spatial scale of these variations also depends on the resolution of the receiving layer. Noise introduced at lower resolutions can influence relatively broad regions, while noise introduced at higher resolutions can affect smaller textures and localized details.

#### Training data and architectural limitations

StyleGAN introduced the Flickr-Faces-HQ (FFHQ) dataset, containing 70,000 facial images at a resolution of 1024×1024.

Compared with CelebA-HQ, FFHQ includes more diverse examples of age, ethnic background, and accessories.

Although the generator architecture supports attribute control, the range of attributes it can learn remains influenced by the diversity of its training data.

The original StyleGAN architecture also has limitations associated with feature normalization. Abnormally strong activation patterns can develop in some feature maps and appear as droplet-shaped visual artifacts in generated images.

Feature normalization and statistical modulation therefore improve controllability without guaranteeing that every visual feature will be represented naturally.

### Style Mixing and Resolution-Dependent Attribute Control

StyleGAN's synthesis layers operate at different spatial resolutions and receive style information independently.

This makes it possible to supply different intermediate latent vectors to different groups of synthesis layers.

**Style Mixing** generates a single image by combining layer-specific styles derived from multiple latent vectors.

#### Mathematical formulation

Consider two input latent vectors, $z_A$ and $z_B$, which are independently transformed by the mapping network into intermediate latent vectors $w_A$ and $w_B$.

Let $\mathcal{S}_B$ denote the set of synthesis layers that receive styles derived from $w_B$.

The intermediate latent vector used at layer $l$ is:

```math
w_l=\begin{cases}
w_B,&l\in\mathcal{S}_B\\
w_A,&l\notin\mathcal{S}_B
\end{cases}
```

Each layer's affine transformation converts its selected $w_l$ into the corresponding scaling and shifting parameters.

Style Mixing does not directly blend the pixels of two generated images. Instead, it selectively replaces the style information used during the synthesis of a single image.

#### Coarse, middle, and fine styles

In facial images generated by the original StyleGAN, different resolution ranges exhibit characteristic forms of attribute control.

| Style group | Resolution | Representative attributes |
|---|---|---|
| Coarse styles | 4×4–8×8 | Facial pose, overall facial shape, hairstyle, presence of glasses |
| Middle styles | 16×16–32×32 | Eye openness, detailed facial structure, intermediate-scale hairstyle features |
| Fine styles | 64×64–1024×1024 | Eye color, hair color, skin tone, lighting, fine textures |

Low-resolution layers primarily influence global structures, whereas high-resolution layers tend to influence finer visual properties.

Consider two intermediate latent vectors:

- $w_A$ generates a front-facing person with brown hair.
- $w_B$ generates a side-facing person with blonde hair.

Applying $w_B$ only to low-resolution layers can produce an image whose pose and overall structure are influenced by $B$, while substantially retaining the hair color associated with $A$.

Conversely, applying $w_B$ to high-resolution layers can introduce color and texture characteristics associated with $B$ while largely preserving the overall facial structure associated with $A$.

This mechanism enables attribute manipulation at different spatial scales.

#### Style Mixing Regularization

If every synthesis layer always receives the same intermediate latent vector during training, neighboring layers may become excessively dependent on receiving correlated style information.

Style Mixing Regularization reduces this dependency.

During training, two latent vectors are used with a certain probability. A boundary layer is randomly selected, and the synthesis network receives:

- Styles derived from the first latent vector before the boundary.
- Styles derived from the second latent vector after the boundary.

The generator consequently learns to produce natural images even when different groups of synthesis layers receive styles from different latent representations.

This reduces excessive dependencies between the style inputs of neighboring layers.

#### Limits of disentanglement

Resolution-dependent attribute separation is an empirical tendency learned during training rather than an explicitly assigned responsibility of each layer.

An individual attribute can be represented across multiple resolutions. Changing the style of one layer may therefore affect attributes associated with other spatial scales.

The mapping network and Style Mixing improve attribute control, but neither guarantees complete disentanglement.

### Relationship Between High-Resolution Generation and Style Control

ProGAN, Neural Style Transfer, AdaIN, AdaIN-based style transfer networks, and StyleGAN operate at different levels of image processing and generation.

Their roles can be distinguished by their inputs, outputs, and underlying mechanisms.

| Technique | Technology type | Input | Core mechanism | Output |
|---|---|---|---|---|
| ProGAN | Image generation model | Latent vector | Progressive expansion of generator and discriminator | New high-resolution image |
| Neural Style Transfer | Image transformation method | Content and style images | Feature map and Gram Matrix-based pixel optimization | Stylized image |
| AdaIN | Feature transformation operation | Content and style features | Channel-wise mean and standard deviation transformation | Transformed feature map |
| AdaIN-based style transfer network | Image transformation model | Content and style images | Feed-forward encoder, AdaIN, and decoder | Stylized image |
| StyleGAN | Style-controlled image generation model | Latent vector and layer-specific noise | Intermediate latent representation and layer-specific style modulation | New image with controllable attributes |

These techniques establish a progression from stable high-resolution synthesis to increasingly flexible manipulation of internal feature representations.

ProGAN divides high-resolution generation into progressively more complex learning stages. Neural Style Transfer distinguishes spatial content representations from statistical style representations. AdaIN provides a direct operation for transforming feature statistics, while AdaIN-based style transfer networks learn to reconstruct images from those transformed representations.

StyleGAN incorporates feature modulation directly into the image synthesis process. By separating latent processing, layer-specific style control, and stochastic noise, it allows different aspects of image generation to be influenced through different information paths.

The central principle is that visual attributes can be manipulated through neural feature representations without directly modifying image pixels. Extending this principle to individual synthesis layers enables control not only over generated image appearance but also over the spatial scale at which visual attributes are modified.`

---

## 🎯 Key Insight

The fundamental idea behind GANs is to replace explicit probability density calculation with a learned adversarial training signal.

The Discriminator identifies differences between real and generated samples, while the Generator learns to reduce those differences. However, producing convincing individual samples is not equivalent to learning the complete data distribution.

Successful GAN design therefore requires three complementary elements: an objective that provides informative learning signals, an optimization process that maintains stable competition, and an architecture that supports the required diversity and control. Independent evaluation connects these elements by revealing which aspects of generation still need improvement.`

---

## 📚 Related Advanced Topics

- [Gan Fundamentals Generator Discriminator](https://zeromathai.com/en/gan-fundamentals-generator-discriminator-course-en/)
- [Gan Adversarial Objective Minimax Nash Equilibrium](https://zeromathai.com/en/gan-adversarial-objective-minimax-nash-equilibrium-course-en/)
- [Gan Training Algorithms And Optimization](https://zeromathai.com/en/gan-training-algorithms-and-optimization-course-en/)
- [Generative Model Quality Diversity And Evaluation](https://zeromathai.com/en/generative-model-quality-diversity-and-evaluation-course-en/)
- [Gan Training Instability And Stabilization](https://zeromathai.com/en/gan-training-instability-and-stabilization-course-en/)
- [Gan Variants Conditional Image Generation And Translation](https://zeromathai.com/en/gan-variants-conditional-image-generation-and-translation-course-en/)
- [High Resolution Image Generation And Style Control](https://zeromathai.com/en/high-resolution-image-generation-and-style-control-course-en/)

---

## ⭐ Note

This GitHub version is adapted from the full ZeroMathAI lecture for repository-friendly reading.

---

## 🔗 Navigation

This is the only lecture in the current set.
