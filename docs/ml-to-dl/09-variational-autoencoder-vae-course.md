# Variational Autoencoder (VAE)

## 📌 Lecture Overview

A Variational Autoencoder (VAE) combines the representation learning structure of an autoencoder with probabilistic modeling and variational inference. Rather than encoding each input as a fixed latent code, a VAE represents it as a probability distribution and learns a probabilistic process for generating data from latent variables.

### From Representation Learning to Generative Modeling

The learning path begins with the encoder–decoder architecture. A conventional autoencoder learns latent representations by reconstructing its inputs. However, successful reconstruction does not guarantee that arbitrarily selected latent codes will produce meaningful data.

A VAE addresses this limitation by defining a prior distribution $p(z)$ and a conditional output distribution $p_{\theta}(x\mid z)$. Together, they form a probabilistic latent variable model:

```math
p_{\theta}(x,z)=p(z)p_{\theta}(x\mid z)
```

This formulation provides a mechanism for generating new data without requiring an original input. However, computing the marginal likelihood and inferring the latent variables responsible for an observation introduce computational challenges.

### From Probabilistic Inference to Optimization

Variational inference addresses the difficulty of computing the true posterior $p_{\theta}(z\mid x)$ by introducing a tractable approximate posterior $q_{\phi}(z\mid x)$.

Through amortized inference, the encoder learns to predict the parameters of this approximate distribution directly from each input, avoiding separate iterative optimization for every observation.

The Evidence Lower Bound (ELBO) connects posterior approximation with generative model learning:

```math
\mathrm{ELBO}(x,\theta,\phi)
=
\mathbb{E}_{z\sim q_{\phi}(z\mid x)}
[\log p_{\theta}(x\mid z)]
-
D_{\mathrm{KL}}\left(
q_{\phi}(z\mid x)\,\|\,p(z)
\right)
```

The first term encourages accurate reconstruction, while the second regularizes the approximate posterior relative to the prior. Maximizing the ELBO allows the encoder and decoder to be optimized jointly without directly evaluating the intractable marginal likelihood.

### Architecture, Decoder Design, and Training

The VAE architecture translates this probabilistic framework into a neural network. The encoder predicts the parameters of a latent distribution, a latent vector is sampled, and the decoder defines a conditional output distribution.

The choice of output distribution determines the reconstruction objective:

- **Gaussian:** Negative log-likelihood for continuous data, corresponding to squared-error minimization under fixed isotropic covariance.
- **Bernoulli:** Binary cross-entropy for binary data.
- **Categorical:** Categorical cross-entropy for categorical data.

Training minimizes the negative ELBO, combining the expected reconstruction loss with KL regularization. Monte Carlo estimation approximates the expected reconstruction loss, while the reparameterization trick enables gradients to propagate through stochastic latent sampling:

```math
\epsilon\sim\mathcal{N}(0,I)
```

```math
z=\mu_{\phi}(x)+\sigma_{\phi}(x)\odot\epsilon
```

These techniques solve complementary problems: Monte Carlo estimation makes the expectation computationally accessible, while reparameterization preserves randomness and provides a differentiable path to the encoder parameters.

### Generation and Latent Space Limitations

Reconstruction uses latent variables obtained from the approximate posterior associated with an observed input. Generation instead samples latent variables from the prior and produces data through the learned conditional distribution:

```math
z\sim p(z)
```

```math
x\sim p_{\theta}(x\mid z)
```

Probabilistic encoding and KL regularization encourage a latent space suitable for generation. Nevertheless, they do not guarantee continuity, completeness, or the automatic separation of meaningful factors of variation. These limitations establish the motivation for examining alternative latent variable structures.

---

## 📖 Full Article

- English  
  https://zeromathai.com/en/variational-autoencoder-vae-course-en/
- Korean  
  https://zeromathai.com/variational-autoencoder-vae-course/

👉 Other languages are available on the website

---

## 📚 Table of Contents

1. [Encoder Decoder Autoencoder](#section-1)
2. [Variational Inference Approximate Posterior](#section-2)
3. [Elbo Variational Optimization](#section-3)
4. [Generative Latent Variable Models](#section-4)
5. [Vae Probabilistic Generation](#section-5)
6. [Output Distribution Decoder Design](#section-6)
7. [Vae Architecture Training Generation](#section-7)
8. [Vae Objective Reparameterization](#section-8)
9. [Vae Limitations Variants](#section-9)

---

<a id="section-1"></a>
## 1. Encoder Decoder Autoencoder

### Encoder–Decoder Architecture and Autoencoders

An Encoder–Decoder is a neural network architecture that transforms input data into an internal representation and uses that representation to produce a desired output. An Autoencoder applies this architecture to reconstruct its own input, learning useful representations of the data through the reconstruction process.

Consider a handwritten digit image with a resolution of 28 × 28 pixels. Although the image contains 784 pixel values, representing the shape of the digit does not necessarily require storing every pixel individually. Information such as stroke direction, thickness, and curvature can be represented more compactly while retaining enough detail to reconstruct an image similar to the original.

An Autoencoder learns such representations directly from data.

### Encoder–Decoder Architecture and Information Flow

The **Encoder** is a neural network that transforms input data into an internal representation suitable for a particular task. For example, it can transform a 784-dimensional handwritten digit image into a 32-dimensional vector.

This vector is not simply a selection of 32 original pixels. It is a learned representation that combines information from multiple input components. It is commonly called a **Latent Code** or **Latent Representation**.

The **Decoder** interprets the information contained in the latent representation and produces the desired output.

Let $x$ denote the input, $h$ the latent representation, and $y$ the output. The information flow is expressed as:

```math
x \xrightarrow{\mathrm{Encoder}} h \xrightarrow{\mathrm{Decoder}} y
```

An Encoder does not necessarily reduce the dimensionality of its input, and a Decoder does not necessarily reconstruct the original data. The architecture defines a transformation from input to internal representation and from internal representation to output.

This flexibility makes the Encoder–Decoder architecture useful across different deep learning models:

- **U-Net:** Extracts image features and produces pixel-level segmentation results. Skip Connections directly transfer intermediate Encoder features to the Decoder.
- **Sequence-to-Sequence:** Transforms an input sentence into an internal representation and generates a new sequence, such as a translated sentence.
- **Encoder–Decoder Transformer:** Uses Attention to represent information from an input sequence and generate an output sequence.

Depending on the characteristics of the data, the Encoder and Decoder can be constructed using MLPs, CNNs, LSTMs, or Attention-based architectures.

### Autoencoders: Learning Features Through Reconstruction

At the beginning of training, an Encoder does not know which information in the input is important. An Autoencoder addresses this problem by training the network to reconstruct the input itself.

If the latent code contains insufficient information, the reconstruction error increases. Minimizing this error encourages the Encoder to extract information that is useful for reconstructing the original data.

The process of producing an output that resembles the input as closely as possible is called **Reconstruction**.

For a handwritten digit image, the Autoencoder operates as follows:

1. **Input:** Receive a 784-dimensional image.
2. **Encoding:** Transform the image into a 32-dimensional latent code.
3. **Decoding:** Reconstruct a 784-dimensional image from the latent code.
4. **Training:** Jointly update the Encoder and Decoder parameters to reduce the difference between the original and reconstructed images.

The architecture can be summarized as:

```text
Input Image (784 dimensions)
|
Encoder
|
Latent Code (32 dimensions)
|
Decoder
|
Reconstructed Image (784 dimensions)
```

Let $x$ represent the input, $h$ the latent code, and $\tilde{x}$ the reconstructed output. The Encoder is represented by the function $f_{\phi}$, and the Decoder by $g_{\theta}$, where $\phi$ and $\theta$ are their respective trainable parameters.

The encoding operation is:

```math
h=f_{\phi}(x)
```

The decoding operation is:

```math
\tilde{x}=g_{\theta}(h)
```

Combining these operations gives:

```math
\tilde{x}=g_{\theta}(f_{\phi}(x))\approx x
```

The training objective is to make the reconstructed output $\tilde{x}$ approximate the original input $x$.

Unlike supervised image classification, an Autoencoder does not require labels identifying which digit appears in an image. The input itself provides the reconstruction target.

Autoencoders are therefore commonly classified as Unsupervised Learning models. They can also be understood from the perspective of Self-Supervised Learning because their training targets are obtained directly from the input data.

### Reconstruction Loss and Representation Learning

**Reconstruction Loss** measures the difference between the original input and its reconstruction.

During the early stages of training, reconstructed images may be blurry or have shapes that differ from the originals. Reconstruction quality improves as the model learns to minimize the reconstruction loss.

#### Mean Squared Error

For continuous numerical data, Mean Squared Error (MSE) can be used as the reconstruction loss.

```math
\mathcal{L}_{\mathrm{recon}}(x,\tilde{x})
=
\frac{1}{d}\sum_{i=1}^{d}(x_i-\tilde{x}_i)^2
```

Here:

- $d$ is the dimensionality of the input.
- $x_i$ is the original value of the $i$-th input component.
- $\tilde{x}_i$ is the corresponding reconstructed value.
- $\mathcal{L}_{\mathrm{recon}}$ is the average squared reconstruction error.

Squaring each difference prevents positive and negative errors from canceling each other out. It also assigns a larger penalty to larger errors.

For example, suppose the original pixel value is $0.9$.

If the reconstructed value is $0.5$, the squared error is:

```math
(0.9-0.5)^2=0.16
```

If the reconstructed value improves to $0.8$, the squared error decreases to:

```math
(0.9-0.8)^2=0.01
```

For a 28 × 28 handwritten digit image, the reconstruction loss is calculated by averaging the squared errors across all 784 pixels.

MSE is one possible reconstruction loss. Other loss functions may be used depending on the characteristics of the data.

#### How Reconstruction Loss Trains Both Networks

Backpropagation calculates the gradients of the reconstruction loss with respect to the trainable parameters of the Encoder and Decoder.

Repeated parameter updates encourage the two networks to perform complementary tasks:

- The Encoder learns to retain information needed for reconstruction in the latent code.
- The Decoder learns to interpret that information and reconstruct the original input more accurately.

The latent representation is therefore learned through the reconstruction objective rather than through manually specified feature labels.

#### Using the Learned Representation

After training, the Encoder can be used independently as a feature extractor.

Instead of supplying all 784 original pixel values to a classification model or clustering algorithm, the learned 32-dimensional latent representation can be used as its input.

Learning useful internal representations directly from data is called **Representation Learning**.

An important distinction is that reconstruction is the direct optimization objective of an Autoencoder, while learning useful feature representations is an intended outcome of that optimization process.

Accurate reconstruction alone does not guarantee that the learned representation will be useful.

### Undercomplete and Overcomplete Autoencoders

A low reconstruction loss does not necessarily indicate successful feature learning.

If the Encoder simply passes the input through unchanged and the Decoder copies it, the reconstruction loss can become zero without requiring the model to extract meaningful features.

To discourage this behavior, constraints must be placed on the latent representation or the training process.

#### Undercomplete Autoencoder

An Undercomplete Autoencoder has a latent code with fewer dimensions than the input.

```math
\dim(x)>\dim(h)
\qquad
\text{(Undercomplete)}
```

For example, transforming a 784-dimensional image into a 32-dimensional latent code forces information to pass through a narrower representation space.

This architectural constraint is called a **Bottleneck**.

The bottleneck encourages the model to represent information needed for reconstruction using fewer components rather than directly copying the input.

However, dimensionality reduction alone does not guarantee useful representation learning.

If the latent dimensionality is excessively small, important information may be lost. Conversely, a highly expressive neural network may memorize training data even when the latent representation has relatively few dimensions.

#### Overcomplete Autoencoder

An Overcomplete Autoencoder has a latent code with more dimensions than the input.

```math
\dim(h)>\dim(x)
\qquad
\text{(Overcomplete)}
```

For example, a 784-dimensional input can be transformed into a 1,024-dimensional latent representation.

The larger representation space allows the model to express a wider range of features. However, it also increases the possibility that the network will simply learn to copy its input.

Additional training constraints are therefore particularly important in overcomplete architectures.

Representative approaches include:

- **Sparsity constraints:** Restrict the number of active components in the latent code.
- **Denoising-based training:** Require the model to reconstruct a clean original input from a noise-corrupted version.

These constraints encourage the model to learn useful representations rather than relying on unrestricted input copying.

#### Architectural Comparison

| Property | Undercomplete Autoencoder | Overcomplete Autoencoder |
|---|---|---|
| Latent dimensionality | Smaller than the input | Larger than the input |
| Example | 784 → 32 | 784 → 1,024 |
| Representation space | Narrower | Wider |
| Main constraint | Dimensional bottleneck | Additional training constraints are particularly important |
| Main risk | Information loss or memorization | Direct input copying |
| Useful feature learning guaranteed | No | No |

The dimensionality of the latent space is only one factor in representation learning. Model capacity and training constraints must also be considered when designing an Autoencoder.

### Deterministic and Stochastic Representations

A conventional Autoencoder typically maps an input to a single fixed latent code. This is known as **Deterministic Encoding**.

When the trained parameters remain fixed, the same input always produces the same latent representation.

**Stochastic Encoding**, in contrast, defines a probability distribution over possible latent codes rather than directly computing a single fixed code.

For example, instead of representing one latent component with a fixed value of $0.8$, a stochastic Encoder can represent it using a normal distribution with a mean of $0.8$ and a standard deviation of $0.1$.

Sampling from this distribution may produce different values, such as $0.76$ or $0.91$.

The same distinction applies to the Decoder. A deterministic Decoder directly computes an output from a latent code, whereas a stochastic Decoder defines a probability distribution over possible outputs.

#### Deterministic Encoder and Decoder

In a deterministic architecture, both networks compute fixed values.

The Encoder computes:

```math
h=f_{\phi}(x)
```

The Decoder computes:

```math
\tilde{x}=g_{\theta}(h)
```

With fixed parameters, the same input produces the same latent code, and the same latent code produces the same reconstructed output.

#### Stochastic Encoder and Decoder

In a stochastic architecture, the Encoder defines a conditional probability distribution over latent codes given the input.

```math
h\sim q_{\mathrm{enc},\phi}(h\mid x)
```

The Decoder defines a conditional probability distribution over possible outputs given the latent code.

```math
\tilde{x}\sim p_{\mathrm{dec},\theta}(\tilde{x}\mid h)
```

Here:

- $q_{\mathrm{enc},\phi}(h\mid x)$ is the probability distribution defined by the Encoder.
- $p_{\mathrm{dec},\theta}(\tilde{x}\mid h)$ is the probability distribution defined by the Decoder.
- The variable following $\mid$ represents the conditioning information.
- The symbol $\sim$ indicates that a value is sampled from the specified probability distribution.

The Encoder distribution depends on the input $x$, while the Decoder distribution depends on the latent code $h$.

A distribution that describes the probability of possible values given particular information is called a **Conditional Probability Distribution**.

#### Deterministic vs. Stochastic Architecture

| Property | Deterministic | Stochastic |
|---|---|---|
| Encoder representation | A fixed latent code | A distribution over latent codes |
| Repeated encoding of the same input | Identical latent code | Potentially different sampled latent codes |
| Decoder representation | A directly computed output | A distribution over possible outputs |
| Repeated decoding of the same latent code | Identical output | Potentially different sampled outputs |
| Mathematical mechanism | Function evaluation | Conditional distribution sampling |

Stochastic representations allow the model to represent different variations of data through probability distributions.

However, introducing randomness into a latent code is not sufficient to construct a useful generative model.

### From Autoencoders to Variational Autoencoders

A conventional Autoencoder learns to reconstruct an observed input through its latent representation. A generative model must additionally support the selection of suitable latent codes and the generation of meaningful data when no original input is provided.

This requires learning an appropriately structured latent space rather than simply introducing randomness into the encoding process.

The **Variational Autoencoder (VAE)** addresses this problem by combining the Autoencoder architecture with a probabilistic latent variable model and Variational Inference.

The Encoder–Decoder architecture provides the underlying information flow, while probabilistic representations allow latent codes and outputs to be described through conditional probability distributions.

The essential distinction is that reconstruction-based feature learning provides the architectural foundation, but meaningful probabilistic generation requires additional structure in how the latent space is modeled and learned.`

---

<a id="section-2"></a>
## 2. Variational Inference Approximate Posterior

### Variational Inference and the Approximate Posterior

Variational Inference (VI) approximates a posterior distribution that is difficult to compute directly using a more tractable probability distribution. Rather than solving a complex probabilistic inference problem exactly, it reformulates inference as an optimization problem over a family of candidate distributions.

Consider a photograph in which one side of a person's face appears darker than the other. Different combinations of facial orientation and lighting conditions can produce similar images. Instead of identifying a single combination as the correct explanation, probabilistic inference represents the plausible underlying conditions as a probability distribution. Variational inference provides a computationally efficient way to approximate this distribution.

### Why the Exact Posterior Is Difficult to Compute

Let $x$ denote the observed data and $z$ denote the latent variables responsible for generating it. In the photograph example, pixel values are observable, whereas facial orientation and lighting conditions are latent.

Bayes' theorem describes how observing $x$ updates the probability distribution over $z$:

```math
p(z\mid x)=\frac{p(x\mid z)p(z)}{p(x)}
```

Each component has a distinct role:

- **Prior distribution $p(z)$:** Represents the possible values of the latent variables before observing the data.
- **Likelihood $p(x\mid z)$:** Describes how likely the observed data is under a particular latent configuration.
- **Marginal likelihood $p(x)$:** Represents the probability or probability density of the observed data after accounting for all possible latent configurations.
- **Posterior distribution $p(z\mid x)$:** Represents the updated distribution over latent variables after observing the data.

The main computational difficulty lies in evaluating the marginal likelihood. For continuous latent variables, it requires integration over the latent space:

```math
p(x)=\int p(x\mid z)p(z)\,dz
```

This integral accounts for the contribution of every possible latent configuration to the probability density of the observation.

Exact evaluation may be feasible for simple probabilistic models. However, as the dimensionality of the latent variables increases or their relationships become more complex, evaluating the integral becomes difficult.

Variational inference addresses this problem by introducing a tractable approximation to the true posterior.

### Variational Inference as Distribution Optimization

The probability distribution used to approximate the true posterior is called the **variational distribution**, denoted by $q(z)$. Its dependence on the observation can be made explicit using the notation $q(z\mid x)$.

For example, a Gaussian distribution can approximate the posterior over facial orientation. Adjusting its mean changes the estimated orientation, while adjusting its variance changes the uncertainty associated with that estimate.

Finding a suitable approximation requires a criterion for measuring the discrepancy between the variational distribution and the true posterior.

#### Kullback–Leibler Divergence

Variational inference commonly uses Kullback–Leibler Divergence (KL Divergence) to measure this discrepancy:

```math
D_{\mathrm{KL}}\left[q(z)\|p(z\mid x)\right]
=
\mathbb{E}_{z\sim q(z)}
\left[
\log\frac{q(z)}{p(z\mid x)}
\right]
```

Equivalently:

```math
D_{\mathrm{KL}}\left[q(z)\|p(z\mid x)\right]
=
\mathbb{E}_{q}[\log q(z)]
-
\mathbb{E}_{q}[\log p(z\mid x)]
```

The divergence evaluates the difference between the log probability densities of the two distributions, weighted by the approximate distribution $q(z)$.

KL Divergence has several important properties:

- It is always nonnegative.
- It equals zero when the two distributions agree almost everywhere.
- It is asymmetric: reversing the order of the distributions can change its value.
- Its expectation is taken over $q(z)$, emphasizing regions where the approximate distribution assigns substantial probability.

The objective of variational inference is to find an approximate distribution that minimizes this divergence from the true posterior. This approach is also known as **Variational Bayes**.

Because the exact posterior is generally difficult to evaluate, practical variational optimization uses a tractable objective equivalent to minimizing the posterior KL Divergence.

### The Variational Family

Searching over all possible probability distributions is computationally impractical. Variational inference therefore restricts the search to a specified collection of candidate distributions called the **variational family**, denoted by $\mathcal{Q}$.

For example, a variational family may consist of all univariate Gaussian distributions with different means and positive variances.

The optimization objective is:

```math
q^*(z)
=
\underset{q(z)\in\mathcal{Q}}{\arg\min}
D_{\mathrm{KL}}\left[q(z)\|p(z\mid x)\right]
```

Here, $\arg\min$ identifies the distribution that minimizes the objective, and $q^*(z)$ is the best approximation available within the selected variational family.

The distinction between the best available approximation and the exact posterior is important. Even successful optimization cannot overcome the representational constraints imposed by the family.

#### Expressiveness versus Computational Efficiency

Suppose the true posterior over facial orientation has two peaks, one near 0 degrees and another near 30 degrees. A single Gaussian distribution cannot accurately represent this bimodal structure, regardless of how its mean and variance are adjusted.

The choice of variational family therefore introduces a fundamental trade-off:

| Property | Simpler variational family | More expressive variational family |
|---|---|---|
| Probability calculations | Easier to evaluate | Potentially more demanding |
| Optimization | Generally easier | Potentially more difficult |
| Representational capacity | Limited | Greater |
| Posterior approximation | May miss complex structures | Can represent more complex structures |

If the true posterior does not belong to $\mathcal{Q}$, approximation error remains even when the optimal distribution is found. Conversely, a more expressive family does not guarantee a better result if its optimization problem is difficult to solve.

The variational family must therefore balance representational capacity against computational tractability.

### Mean-Field Approximation

When a model contains multiple latent variables, its posterior is a joint distribution describing both individual possibilities and combinations of latent values.

For a photograph, these variables might represent facial orientation, lighting, and facial expression. As the number of latent variables grows, representing and computing their dependencies becomes increasingly difficult.

The **mean-field approximation** simplifies the joint variational distribution by assuming that its latent components are mutually independent:

```math
q(z)=\prod_{j=1}^{m}q_j(z_j)
```

For three latent variables, this becomes:

```math
q(z_1,z_2,z_3)
=
q_1(z_1)q_2(z_2)q_3(z_3)
```

If $z_1$, $z_2$, and $z_3$ represent facial orientation, lighting, and facial expression, respectively, then $q_1$, $q_2$, and $q_3$ represent their individual approximate distributions.

Expressing a joint distribution as a product of component distributions is called **factorization**.

#### Selecting Component Distributions

Each factor can use a distribution appropriate to the type of latent variable it represents.

| Latent variable type | Example | Distribution | Parameter representation |
|---|---|---|---|
| Continuous | Facial orientation | Gaussian | Mean and variance |
| Binary | Lighting switched on or off | Bernoulli | Probability parameter, obtainable through a sigmoid function |
| Categorical | One of several facial expressions | Categorical | Category probabilities, obtainable through a softmax function |

For categorical variables, softmax produces probabilities whose sum is one.

This flexibility allows the factorized approximation to accommodate different types of latent variables while maintaining a simplified joint structure.

#### Limitations of the Independence Assumption

Mean-field approximation reduces computational complexity but cannot directly represent dependencies between latent variables.

For example, the true posterior may assign high probability to a particular combination of facial orientation and lighting. An independent approximation may fail to capture this relationship.

Two distinctions are essential:

- Independence is a constraint imposed on the approximate distribution, not necessarily a property of the true posterior or the underlying latent variables.
- Although the variational distribution factorizes into independent components, those components share an overall optimization objective. Consequently, their optimization processes can still influence one another.

Mean-field approximation simplifies the distribution's structure without making the entire optimization problem independent across its factors.

### Parameterization and Variational Optimization

Rather than adjusting the probability density independently at every point in the latent space, variational inference can represent a distribution using a finite set of adjustable parameters.

This process is called **parameterization**. The values controlling the approximate distribution are called **variational parameters**, commonly denoted by $\phi$.

A parameterized variational distribution can be written as:

```math
q(z;\phi)=q_\phi(z)
```

For a univariate Gaussian distribution:

```math
q_\phi(z)=\mathcal{N}(z;\mu,\sigma^2)
```

with variational parameters:

```math
\phi=(\mu,\sigma^2)
```

The mean $\mu$ determines the center of the distribution, while the positive variance $\sigma^2$ determines its spread.

Parameterization transforms the search over probability distributions into an optimization problem over their parameters:

```math
\phi^*
=
\underset{\phi}{\arg\min}
D_{\mathrm{KL}}\left[q_\phi(z)\|p(z\mid x)\right]
```

Instead of searching directly for an arbitrary probability distribution, the optimization process searches for parameter values that produce a suitable approximation.

The general procedure consists of initializing the variational parameters, evaluating the optimization objective, and repeatedly updating the parameters to improve the approximation. This formulation makes standard numerical optimization techniques applicable to probabilistic inference.

#### Factorization, Parameterization, and Optimization

These three mechanisms address different aspects of the inference problem:

| Mechanism | Role |
|---|---|
| Factorization | Simplifies the structure of the approximate joint distribution by decomposing it into factors. |
| Parameterization | Represents the approximate distribution using adjustable numerical parameters. |
| Optimization | Determines parameter values that produce a suitable posterior approximation. |

Factorization controls the structure of the distribution. Parameterization determines how that structure can be adjusted. Optimization searches for the most appropriate parameter values under the chosen objective.

### Connection to ELBO and Variational Autoencoders

Although parameterization makes distribution optimization more manageable, it does not eliminate the original difficulty of evaluating the true posterior.

Practical variational inference therefore maximizes the **Evidence Lower Bound (ELBO)** rather than directly minimizing the KL Divergence to the true posterior. When the observed data and probabilistic model are fixed, these two optimization problems are equivalent.

A Variational Autoencoder (VAE) combines this variational inference framework with neural networks. Its encoder computes the parameters of an approximate posterior conditioned on the input data, and the network is trained using an ELBO-based objective.

This allows the model to estimate a probability distribution over latent variables without explicitly computing the exact posterior.

The effectiveness of this approximation depends on both the representational capacity of the chosen variational family and the quality of its optimization. A restrictive family may fail to capture important posterior structures, while a more expressive family may introduce greater computational and optimization demands.`

---

<a id="section-3"></a>
## 3. Elbo Variational Optimization

### ELBO: Variational Optimization

The Evidence Lower Bound (ELBO) is an optimization objective that enables posterior approximation without explicitly computing the exact posterior distribution. It provides the mathematical foundation for connecting variational inference with neural network training.

Consider estimating the direction of a person's head from a facial image. Determining whether the head is turned by 30 or 35 degrees may be difficult, so the uncertainty can be represented by a probability distribution rather than a single angle. When multiple latent factors, such as facial expression, lighting, and facial structure, interact in complex ways, computing the exact posterior becomes difficult. ELBO provides a criterion for optimizing an approximate distribution under these conditions.

#### Posterior Approximation as an Optimization Problem

Let $x$ denote observed data and $z$ denote latent variables. The posterior distribution $p(z\mid x)$ describes the probability distribution of the latent variables after observing the data.

Variational inference introduces a variational distribution $q(z)$ to approximate the true posterior. Given a variational family $\mathcal{Q}$, the objective is to find the distribution that minimizes the KL divergence from the approximate distribution to the true posterior:

```math
q^*(z)=\underset{q(z)\in\mathcal{Q}}{\arg\min}
D_{\mathrm{KL}}\left[q(z)\,\|\,p(z\mid x)\right]
```

KL divergence is nonnegative and becomes zero when the two distributions agree almost everywhere. However, evaluating this objective directly requires access to the posterior distribution that variational inference is intended to approximate.

An alternative objective is therefore needed to preserve the optimization goal while avoiding explicit posterior computation.

#### Why Direct KL Divergence Evaluation Is Difficult

The KL divergence between the approximate posterior and the true posterior is defined as

```math
D_{\mathrm{KL}}\left[q(z)\,\|\,p(z\mid x)\right]
=
\mathbb{E}_{z\sim q(z)}
\left[
\log\frac{q(z)}{p(z\mid x)}
\right]
```

This expression measures the discrepancy between the two distributions through the expected log-density ratio under $q(z)$.

Computing the true posterior requires several components of the probabilistic model:

- **Prior $p(z)$:** The distribution of latent variables before observing data.
- **Likelihood $p(x\mid z)$:** Describes how well a particular latent variable value explains the observed data.
- **Joint distribution $p(x,z)$:** The joint probability distribution of observations and latent variables.
- **Marginal likelihood $p(x)$:** The probability or probability density of the observed data after accounting for all possible latent variables. It is also called the evidence.

These quantities are related through

```math
p(x,z)=p(z)p(x\mid z)
```

```math
p(x)=\int p(x,z)\,dz
=\int p(z)p(x\mid z)\,dz
```

Bayes' theorem then gives

```math
p(z\mid x)=\frac{p(x,z)}{p(x)}
```

For continuous latent variables, marginalization requires integration. For discrete latent variables, it requires summation over possible values. Exact marginalization becomes difficult when the latent space is high-dimensional or dependencies between variables are complex.

To see how this difficulty affects variational inference, expand the KL divergence:

```math
D_{\mathrm{KL}}\left[q(z)\,\|\,p(z\mid x)\right]
=
\mathbb{E}_{q(z)}[\log q(z)]
-
\mathbb{E}_{q(z)}[\log p(z\mid x)]
```

Using Bayes' theorem, the log-posterior becomes

```math
\log p(z\mid x)
=
\log p(x,z)-\log p(x)
```

Substituting this expression gives

```math
\begin{aligned}
D_{\mathrm{KL}}\left[q(z)\,\|\,p(z\mid x)\right]
={}&
\mathbb{E}_{q(z)}[\log q(z)]\\
&-\mathbb{E}_{q(z)}[\log p(x,z)]\\
&+\log p(x)
\end{aligned}
```

The difficulty is concentrated in the log marginal likelihood $\log p(x)$. However, when the observed data and probabilistic model are fixed, this quantity is constant with respect to $q(z)$.

Consequently, the exact KL divergence does not need to be evaluated to determine which approximate distribution provides a better solution.

#### Deriving the Evidence Lower Bound

Suppose two candidates have objective values $C+3$ and $C+7$. Even without knowing the value of $C$, the first candidate has the smaller objective value. A shared additive constant does not affect the choice of an optimal candidate.

The same principle applies to variational optimization. Removing the constant $\log p(x)$ from the KL divergence and reversing the signs of the remaining terms converts the minimization problem into a maximization problem.

Define the resulting objective as

```math
\mathcal{L}(q)
=
\mathbb{E}_{q(z)}[\log p(x,z)]
-
\mathbb{E}_{q(z)}[\log q(z)]
```

This objective consists of the expected log-joint probability and the entropy of the approximate distribution.

Rearranging the expanded KL divergence yields the fundamental identity

```math
\log p(x)
=
\mathcal{L}(q)
+
D_{\mathrm{KL}}\left[q(z)\,\|\,p(z\mid x)\right]
```

Since KL divergence is nonnegative,

```math
D_{\mathrm{KL}}\left[q(z)\,\|\,p(z\mid x)\right]
\geq 0
```

it follows that

```math
\mathcal{L}(q)\leq\log p(x)
```

The objective $\mathcal{L}(q)$ is therefore called the **Evidence Lower Bound (ELBO)**. It is a lower bound on the log marginal likelihood, and the gap between the bound and the log marginal likelihood is exactly the KL divergence between the approximate posterior and the true posterior.

For example, suppose a fixed probabilistic model has a log marginal likelihood of $-10$:

| ELBO | KL divergence | Interpretation |
|---:|---:|---|
| -18 | 8 | A larger discrepancy between the approximate and true posteriors |
| -12 | 2 | A smaller discrepancy |
| -10 | 0 | The approximate and true posteriors agree almost everywhere |

Increasing ELBO reduces the approximation error measured by KL divergence, even when the exact log marginal likelihood is unknown.

For fixed observed data and a fixed probabilistic model, the two optimization problems are equivalent:

```math
\underset{q\in\mathcal{Q}}{\arg\min}
D_{\mathrm{KL}}\left[q(z)\,\|\,p(z\mid x)\right]
=
\underset{q\in\mathcal{Q}}{\arg\max}
\mathcal{L}(q)
```

Both objectives identify the same optimal approximate distribution within the chosen variational family.

ELBO does not eliminate every computational difficulty. The joint distribution must still be evaluable, and expectations under the approximate distribution must be computable or estimable. Its central advantage is that posterior approximation no longer requires the exact marginal likelihood.

#### Decomposing ELBO into Two Terms

The ELBO becomes easier to interpret by factorizing the joint distribution into the prior and likelihood:

```math
p(x,z)=p(z)p(x\mid z)
```

Substituting this factorization into the ELBO gives

```math
\begin{aligned}
\mathcal{L}(q)
={}&
\mathbb{E}_{q(z)}[\log p(z)]\\
&+\mathbb{E}_{q(z)}[\log p(x\mid z)]\\
&-\mathbb{E}_{q(z)}[\log q(z)]
\end{aligned}
```

Combining the expected log-prior and expected log-density of the approximate distribution produces the negative KL divergence from $q(z)$ to $p(z)$.

The resulting decomposition is

```math
\mathcal{L}(q)
=
\mathbb{E}_{q(z)}[\log p(x\mid z)]
-
D_{\mathrm{KL}}\left[q(z)\,\|\,p(z)\right]
```

This form reveals two complementary components of variational optimization.

**Expected log-likelihood**

```math
\mathbb{E}_{q(z)}[\log p(x\mid z)]
```

This term measures how well latent variables drawn from the approximate distribution explain the observed data, on average.

For a facial image showing a person looking to the right, maximizing the expected log-likelihood encourages the approximate distribution to assign higher probability to latent values that explain that direction.

**Prior regularization**

```math
D_{\mathrm{KL}}\left[q(z)\,\|\,p(z)\right]
```

This term measures how far the approximate distribution departs from the prior. Because it is subtracted from the expected log-likelihood, a larger divergence from the prior reduces ELBO when the other term remains unchanged.

The objective therefore accounts for both the explanatory power of latent variables and the probabilistic information encoded in the prior.

#### Posterior KL Divergence vs. Prior KL Divergence

The two KL divergence expressions appearing in variational inference serve different purposes.

| Property | Posterior KL divergence | Prior KL divergence |
|---|---|---|
| Distributions compared | $q(z)$ and $p(z\mid x)$ | $q(z)$ and $p(z)$ |
| Mathematical expression | $D_{\mathrm{KL}}[q(z)\,\|\,p(z\mid x)]$ | $D_{\mathrm{KL}}[q(z)\,\|\,p(z)]$ |
| Role | Measures posterior approximation error | Regularizes the approximate distribution |
| Computational difficulty | Difficult to evaluate directly because the true posterior is intractable | Can be computed or efficiently estimated depending on the distribution families |
| Relationship to ELBO | Determines the gap between ELBO and the log marginal likelihood | Appears explicitly as a term in ELBO |

The posterior KL divergence is the quantity variational inference ultimately seeks to minimize. The prior KL divergence is a component of the alternative objective used to achieve that goal.

ELBO transforms an intractable posterior approximation problem into an optimization problem involving expected log-likelihood and prior regularization.

#### The Likelihood–Prior Tradeoff

Suppose the prior assigns a high probability to a person facing forward, but the observed image clearly shows the person looking to the right. The approximate posterior should incorporate the evidence supplied by the image rather than simply reproduce the prior.

The two ELBO terms account for these competing influences:

- **Maximizing only the expected log-likelihood:** Probability may become excessively concentrated around particular latent values that explain the data, without accounting for prior information.
- **Minimizing only the prior KL divergence:** The approximate distribution moves toward the prior without incorporating new information from the observation.
- **Optimizing both terms together:** The approximate distribution accounts for both the observed evidence and the prior.

A substantial departure from the prior is not necessarily an undesirable inference result. When the observed data provides sufficiently strong evidence, the approximate posterior can legitimately differ considerably from the prior.

This balance is known as the **Likelihood–Prior Tradeoff**.

#### Negative ELBO as a Regularized Loss

A conventional regularized machine learning objective can be expressed as

```math
E_{\mathrm{aug}}
=
E_{\mathrm{train}}+\lambda\Omega
```

where

- $E_{\mathrm{train}}$ is the training loss.
- $\Omega$ is the regularization term.
- $\lambda$ controls the strength of regularization.

Negating ELBO converts its maximization objective into a minimization objective with a similar structure:

```math
-\mathcal{L}(q)
=
-\mathbb{E}_{q(z)}[\log p(x\mid z)]
+
D_{\mathrm{KL}}\left[q(z)\,\|\,p(z)\right]
```

The negative expected log-likelihood corresponds to the data-dependent loss, while the prior KL divergence corresponds to the regularization term.

An important distinction is that the coefficient of the KL divergence term in the standard ELBO is fixed at $1$. It is not an independently selected regularization coefficient.

#### Optimizing Variational Parameters

In practice, variational optimization adjusts the parameters that define the approximate distribution.

Let $q_\phi(z)$ denote a parameterized variational distribution, where $\phi$ represents its variational parameters. For a Gaussian distribution, changing its mean and variance adjusts the central location and uncertainty of the latent variables.

The optimization objective becomes

```math
\phi^*
=
\underset{\phi}{\arg\max}
\mathcal{L}(q_\phi)
```

Rather than directly constructing the exact posterior, the optimization procedure searches for parameters that maximize ELBO within the selected distribution family.

The relationship between the main quantities can be summarized as follows:

```text
Variational parameters
|
v
Approximate distribution q
|
+--> Expected log-likelihood
|
+--> Prior KL divergence
|
v
Evidence Lower Bound
|
v
Optimize variational parameters
```

#### Limitations of ELBO Optimization

Maximizing ELBO does not guarantee that the approximate distribution will exactly match the true posterior.

The quality of the approximation depends on the expressive capacity of the chosen variational family. For example, a single Gaussian distribution cannot perfectly represent a posterior with multiple distinct modes.

Even when the best distribution within the selected family has been found, a nonzero posterior KL divergence may remain because the true posterior cannot be represented by that family.

Variational optimization must therefore account for two considerations:

- The expressive capacity of the approximate distribution.
- The computational efficiency of evaluating and optimizing the objective.

ELBO avoids the need to compute the exact marginal likelihood, but it still requires evaluation of the joint distribution and computation or estimation of expectations under the approximate distribution.

#### Connecting Variational Optimization to VAEs

A Variational Autoencoder applies this optimization framework to neural network training.

The encoder computes the parameters of an approximate distribution from observed data. The decoder models the conditional probability distribution of the data given latent variables. Both networks are trained jointly to maximize ELBO.

The expected log-likelihood encourages latent variables to explain the observations, while the prior KL divergence accounts for deviations from the model's prior distribution.

ELBO thus provides a mathematically grounded objective that connects posterior approximation, probabilistic inference, and generative model training without requiring explicit computation of the exact posterior.`

---

<a id="section-4"></a>
## 4. Generative Latent Variable Models

### Generative Latent Variable Models

A generative model learns the probabilistic structure of observed data to produce new samples with similar characteristics. Rather than simply identifying features within an input, it must capture how those features occur together and depend on one another.

Consider facial images. Generating realistic faces requires more than learning the appearance of individual eyes, noses, and mouths. The model must also capture how these elements change together with facial orientation and expression. Independently sampling pixel values would rarely produce a meaningful image.

Latent variable models address this problem by representing complex dependencies through underlying, unobserved factors. A Variational Autoencoder (VAE) is a representative generative latent variable model that learns both data representations and a probabilistic latent space suitable for generating new samples.

### Generative Models and Data Distributions

Let $x$ denote observed data and $p(x)$ its probability distribution. A generative model learns the characteristics of this distribution so that it can generate new samples resembling the observed data.

Generative models can be broadly divided into two categories according to how they represent and learn data distributions:

| Model category | Learning mechanism | Representative models |
|---|---|---|
| Likelihood-based models | Learn using data likelihoods or likelihood-related approximate objectives | Autoregressive models, VAEs, flow-based models, diffusion models |
| Implicit models | Learn a sampling process without directly evaluating the data probability density | Generative Adversarial Networks (GANs) |

Likelihood-based models evaluate how well their probability distributions explain observed data. Depending on the model, training may involve exact likelihood calculations or approximate objectives related to likelihood.

Implicit models instead learn a process that generates samples resembling real data. GANs, for example, use a discriminator that learns to distinguish generated samples from real ones.

For high-dimensional data such as images, directly representing every dependency between individual components is difficult. Latent variable models introduce shared underlying factors to represent these dependencies.

### Why Introduce Latent Variables?

When a person turns their head, the position of the nose, the appearance of the eyes, and the facial outline change together. Although many pixels change, facial orientation acts as a common underlying factor.

Similarly, changes in facial expression affect the mouth, cheeks, and areas surrounding the eyes simultaneously.

Ordinary facial images contain pixel values but do not explicitly specify facial orientation or the intensity of a smile. A **latent variable** is an unobserved variable that influences the process through which observed data is generated.

Let:

- $x$ represent observed data.
- $z$ represent latent variables.
- $p(z)$ represent the prior distribution over latent variables.
- $p(x\mid z)$ represent the conditional distribution of observed data given latent variables.

The prior determines how latent variables are selected. The conditional distribution determines what data can be generated from a particular latent representation.

The generative process consists of two sampling operations:

```math
z\sim p(z)
```

```math
x\sim p(x\mid z)
```

First, a latent variable is sampled from the prior. Then, observed data is sampled from the corresponding conditional distribution.

The same latent variable can produce samples with different details because the conditional distribution describes possible observations rather than necessarily specifying a single fixed output.

When multiple observed components depend on the same latent variables, their variations can be represented jointly. If the latent space has fewer dimensions than the observed data, it can also provide a compact representation.

The primary purpose of introducing latent variables, however, is not merely dimensionality reduction. It is to represent complex dependencies between observed components through shared underlying factors.

### Joint Distribution and Marginal Likelihood

During training, the model receives observed data $x$, but the latent variable $z$ responsible for generating that observation is generally unknown.

For example, a nearly frontal facial image might be generated from a latent representation corresponding to a directly forward-facing orientation or from one corresponding to a slightly rotated head.

The model must therefore consider the contributions of possible latent variables rather than relying on a single known latent representation.

Let $\theta$ denote the trainable parameters of the conditional distribution. The joint distribution of observed and latent variables is:

```math
p_\theta(x,z)=p(z)p_\theta(x\mid z)
```

This factorization combines the probability distribution over latent variables with the conditional distribution of observations.

#### Marginalization

Marginalization removes unobserved variables by aggregating their possible contributions. For discrete latent variables, this involves summation. For continuous latent variables, it involves integration.

The marginal distribution of observed data is:

```math
p_\theta(x)=\int p_\theta(x,z)\,dz
```

Substituting the joint distribution gives:

```math
p_\theta(x)=\int p(z)p_\theta(x\mid z)\,dz
```

Each possible latent variable contributes according to both its prior probability density and the conditional probability or density of the observed data.

When considered as a function of the model parameters $\theta$ for a fixed observation $x$, $p_\theta(x)$ is called the **marginal likelihood**.

It measures how well the model explains observed data without requiring knowledge of the latent variables that generated it. For continuous observations, this quantity represents a probability density rather than the probability of an individual observation.

#### The Intractable Integral Problem

Computing the marginal likelihood exactly can become difficult when the latent space is high-dimensional or the conditional distribution is complex.

The integral must account for all possible latent variables and their contributions to the observed data distribution. This computational difficulty is known as the intractable integral problem.

VAEs address this difficulty by modeling conditional distributions with neural networks and using variational inference to support optimization without requiring exact marginal likelihood evaluation.

### Latent Variable Models vs. Autoregressive Models

Autoregressive models represent dependencies directly between observed data components.

For example, a sentence can be generated by selecting each word conditionally on previously selected words.

For data containing $d$ components, the autoregressive factorization is:

```math
p(x)=\prod_{i=1}^{d}p(x_i\mid x_1,\ldots,x_{i-1})
```

The complete data distribution is expressed as a product of conditional distributions over observed components.

The distinction between the two modeling approaches is structural:

| Property | Autoregressive model | Latent variable model |
|---|---|---|
| Dependency representation | Conditional relationships between observed components | Shared unobserved factors |
| Distribution structure | Product of conditional distributions | Marginalization over latent variables |
| Generation mechanism | Generate components conditionally on previous components | Sample latent variables and generate observations conditionally |
| Latent marginalization | Not required by the autoregressive factorization itself | Required to obtain the marginal data distribution |

These approaches are not mutually exclusive and can be combined. However, introducing unobserved latent variables creates an additional marginalization requirement.

### Core Design Problems

A generative latent variable model must address three fundamental design problems:

1. **Prior distribution design:** Define $p(z)$ so that new latent variables can be sampled efficiently.
2. **Conditional distribution design:** Model $p_\theta(x\mid z)$ so that complex observations can be generated from latent variables.
3. **Efficient learning:** Optimize model parameters even when the marginal likelihood cannot be evaluated exactly.

These requirements distinguish a probabilistic generative model from a system that merely learns compact representations of existing observations.

### Latent Spaces Suitable for Generation

Suppose an autoencoder trained on MNIST represents each handwritten digit using two numerical values. Each image can then be represented as a point in a two-dimensional latent space.

If the autoencoder learns meaningful features, visually similar digits may cluster together, while digits with different characteristics may occupy separate regions. Such clustering and separation are useful for feature extraction and similarity-based retrieval.

However, a latent space that supports accurate reconstruction is not necessarily suitable for generation.

Suppose representations of digits 1 and 7 occupy separate regions. Positions between those regions may have been rarely encountered during training. Supplying a latent variable from such a position to the decoder may produce a meaningless image.

A latent space suitable for generation should exhibit two important properties:

- **Latent space continuity:** Nearby latent variables produce similar observations, and gradual changes in latent variables lead to gradual changes in generated results.
- **Latent space completeness:** Regions with substantial probability under the prior can produce meaningful observations.

Completeness does not require every possible latent coordinate to generate meaningful data. It concerns the regions that are likely to be sampled from the prior.

#### Deterministic and Probabilistic Representations

A conventional autoencoder maps an input to a fixed latent representation and learns to reconstruct the input from that representation.

A VAE instead represents each input through a probability distribution over latent variables.

For example, rather than associating an image of the digit 1 with a single coordinate, a VAE learns to reconstruct its characteristics from multiple latent variables sampled around that coordinate.

This encourages the decoder to produce stable results under small variations in latent variables.

However, probabilistic encoding alone does not guarantee a well-structured generative latent space. If the latent distributions associated with different inputs remain widely separated, sampling between them may still produce poor results.

VAEs therefore combine reconstruction with regularization toward a shared prior distribution.

### Learning a Generative Latent Space

Although the generative process proceeds from $z$ to $x$, training requires inference in the opposite direction: determining which latent variables could explain an observed input.

The true posterior distribution is:

$p_\theta(z\mid x)$.

Because its evaluation depends on the marginal likelihood, computing this posterior directly can be difficult.

A VAE introduces an approximate posterior $q_\phi(z\mid x)$, where $\phi$ denotes the trainable encoder parameters. The encoder typically computes the mean and variance of a Gaussian distribution associated with the input.

A latent variable is sampled from this distribution and passed to the decoder.

The learning objective combines two complementary requirements:

- **Reconstruction:** Preserve information about the input by increasing its expected conditional log-likelihood.
- **Latent regularization:** Reduce the KL divergence between the approximate posterior and the prior.

These requirements are combined in the Evidence Lower Bound (ELBO):

```math
\mathcal{L}(x;\theta,\phi)
=
\mathbb{E}_{z\sim q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
-
D_{\mathrm{KL}}[q_\phi(z\mid x)\|p(z)]
```

The encoder and decoder are trained to maximize this objective, which provides a lower bound on the log marginal likelihood.

The reconstruction term encourages latent representations to retain information needed to explain the input. The KL divergence term discourages input-specific latent distributions from deviating excessively from the shared prior.

Their complementary roles become clear when considering the MNIST latent space:

| Training objective | Effect on latent representations | Limitation |
|---|---|---|
| Reconstruction alone | Preserves digit characteristics and supports input reconstruction | Latent distributions may be arranged irregularly, making new latent variables difficult to select |
| KL divergence alone | Encourages approximate posteriors to approach the prior | Removes the training incentive to preserve information distinguishing different digits |
| Combined objective | Preserves input characteristics while regularizing latent distributions toward a common prior | Does not guarantee meaningful generation throughout the latent space |

The combined objective balances reconstruction quality against the probabilistic structure required for generating new observations.

Regularization can improve latent space continuity and completeness, but it does not guarantee that every latent coordinate produces a realistic sample. Generation quality also depends on the suitability of the prior, the expressiveness of the latent distributions, and how effectively the decoder has been trained.

### The Prior as a Basis for Generation

Generating new data with a trained VAE does not require an existing input. Consequently, the model needs a distribution from which latent variables can be sampled independently of the encoder.

A common choice is the standard normal prior:

```math
p(z)=\mathcal{N}(z;0,I)
```

For a latent vector containing $m$ dimensions, this distribution factorizes as:

```math
p(z)=\prod_{j=1}^{m}\mathcal{N}(z_j;0,1)
```

Here, $I$ denotes the identity matrix. Each latent dimension has zero mean and unit variance, and the covariance between distinct dimensions is zero.

For this multivariate Gaussian distribution, the covariance structure implies statistical independence between dimensions. Each latent component can therefore be sampled independently.

#### Statistical Independence vs. Semantic Independence

Changing individual latent dimensions can reveal how learned representations influence generated observations.

Suppose different facial variation factors are represented by separate latent dimensions:

- Changing $z_1$ gradually modifies facial orientation.
- Changing $z_2$ modifies the intensity of a smile.
- Changing both dimensions produces combinations of facial orientations and expressions.

This behavior is possible when the learned representation separates the corresponding variation factors.

However, statistical independence under the prior does not guarantee semantic independence in the learned latent representation. A single latent dimension may influence several underlying factors simultaneously.

An independently factorized Gaussian prior therefore provides a convenient sampling structure, not a guarantee that each latent dimension corresponds to a distinct interpretable feature.

### Training and Generation Use Different Sampling Distributions

The central distinction between training and generation is the distribution from which latent variables are sampled.

During training, an observed input $x$ is used to construct an approximate posterior. A latent variable is sampled from that posterior and passed to the decoder for reconstruction:

```math
x
\xrightarrow{q_\phi(z\mid x)}
z
\xrightarrow{p_\theta(x\mid z)}
\tilde{x}
```

The encoder performs approximate inference, while the decoder learns the conditional relationship between latent variables and observed data.

During generation, the latent variable is sampled directly from the prior:

```math
z\sim\mathcal{N}(0,I)
```

A new observation is then sampled from the learned conditional distribution:

```math
x_{\mathrm{new}}\sim p_\theta(x\mid z)
```

Neither an existing observation nor the encoder is required for this generative process.

| Component | Role in training | Role in generation |
|---|---|---|
| Prior $p(z)$ | Provides the reference distribution for latent regularization | Supplies new latent variables |
| Encoder $q_\phi(z\mid x)$ | Performs approximate inference from observed inputs | Not required |
| Decoder $p_\theta(x\mid z)$ | Learns to explain observed data from sampled latent variables | Defines the conditional distribution of new observations |

The defining characteristic of a VAE is that it learns more than an internal representation of observed data. It learns a probabilistic latent structure that supports sampling and generation.

The prior provides a mechanism for selecting latent variables, the decoder models how observations arise from those variables, and the encoder enables the generative structure to be learned through approximate inference.`

---

<a id="section-5"></a>
## 5. Vae Probabilistic Generation

### VAE Probabilistic Generation

A Variational Autoencoder (VAE) extends the reconstruction capabilities of a conventional autoencoder into a probabilistic framework for generating new data. Rather than encoding each observation as a fixed latent vector, it represents the observation through a latent probability distribution and learns how to generate data from sampled latent variables.

The central idea is to separate latent variable inference from data generation while connecting both processes through a shared, regularized latent space.

### From Deterministic Encoding to a Generative Latent Space

A conventional autoencoder can learn compact representations without necessarily producing a latent space suitable for generation.

Consider an MNIST handwritten digit image containing 784 pixels arranged in a 28 × 28 grid. An encoder might compress this image into a two-dimensional latent vector such as $[2.1, 0.8]$. Images with similar characteristics may occupy nearby positions, while images representing different digits may form separate clusters.

Although this organization is useful for classification and similarity search, regions between clusters may remain insufficiently explored during training. Sampling a latent vector between clusters representing digits 1 and 7 could therefore produce an unrecognizable image.

A generative latent space should exhibit two important properties:

- **Latent Space Continuity:** Nearby latent variables should generate similar observations, and gradual changes in latent variables should produce gradual changes in generated data.
- **Latent Space Completeness:** Regions from which latent variables are likely to be sampled should reliably produce meaningful observations.

VAE encourages these properties through stochastic encoding and prior regularization.

Instead of mapping an observation to a fixed coordinate such as $2.0$, the encoder can define a Gaussian distribution with mean $2.0$ and standard deviation $0.3$. Different samples from this distribution, such as $1.8$, $2.1$, and $2.3$, can then be used to reconstruct the same observation.

A typical Gaussian variational encoder defines the following distribution:

```math
q_{\phi}(z\mid x)
=
\mathcal{N}\left(
z;
\mu_{\phi}(x),
\operatorname{diag}(\sigma_{\phi}^{2}(x))
\right)
```

Here:

- $x$ is the observed input.
- $z$ is the latent variable.
- $\phi$ represents the encoder parameters.
- $\mu_{\phi}(x)$ is the latent mean vector.
- $\sigma_{\phi}^{2}(x)$ is the latent variance vector.

The diagonal covariance structure assumes conditional independence between latent dimensions given the observation $x$.

Stochastic encoding alone, however, does not ensure that different input distributions occupy compatible regions of the latent space. VAE therefore regularizes these distributions toward a common prior $p(z)$.

Reconstruction encourages latent variables to retain information about individual observations, while KL divergence discourages irregular separation between latent distributions and the prior.

Optimizing reconstruction alone may produce a latent space unsuitable for generation. Conversely, minimizing KL divergence alone may eliminate information that distinguishes observations. Their joint optimization encourages a latent space that supports both reconstruction and generation, although meaningful generation at every latent position is not guaranteed.

### Probabilistic Structure of the Generative Model

Complex observations such as images and sentences contain dependencies between their constituent elements.

An autoregressive model represents these dependencies by factorizing the joint distribution into sequential conditional probabilities:

```math
p(x)
=
\prod_{i=1}^{d}
p(x_i\mid x_1,\ldots,x_{i-1})
```

A VAE instead introduces latent variables that represent underlying factors shared across observed elements. In facial images, for example, orientation and expression can influence many pixels simultaneously.

The generative process begins by sampling a latent variable from a prior:

```math
z\sim p(z)
```

An observation is then sampled from a conditional distribution defined by the decoder:

```math
x\sim p_{\theta}(x\mid z)
```

Together, these distributions define the joint probability model:

```math
p_{\theta}(x,z)
=
p(z)p_{\theta}(x\mid z)
```

The prior $p(z)$ determines how latent variables are selected, while the conditional distribution $p_{\theta}(x\mid z)$ determines how observations are generated from them. The parameter vector $\theta$ represents the learned decoder parameters.

During training, only the observation $x$ is available. The latent variable responsible for generating it is unknown. For continuous latent variables, the marginal likelihood is therefore obtained by integrating over all possible latent values:

```math
p_{\theta}(x)
=
\int p(z)p_{\theta}(x\mid z)\,dz
```

Learning a probabilistic generative model involves three related design problems:

1. Defining a prior distribution from which latent variables can be sampled efficiently.
2. Constructing a neural decoder that parameterizes the conditional output distribution.
3. Developing a tractable optimization procedure despite the difficulty of evaluating the marginal likelihood.

Autoregressive and latent variable models are not mutually exclusive. A VAE can also employ an autoregressive conditional output distribution.

### Designing the Latent Prior

The prior provides a mechanism for generating latent variables without requiring an existing observation.

A common choice is the multivariate standard Gaussian distribution:

```math
p(z)=\mathcal{N}(z;0,I)
```

For a $k$-dimensional latent vector, this distribution factorizes into independent standard Gaussian components:

```math
p(z)
=
\prod_{j=1}^{k}
\mathcal{N}(z_j;0,1)
```

Each latent dimension has unit variance, and the covariance between distinct dimensions is zero. Because the distribution is Gaussian, this structure implies statistical independence between its components.

Consequently, each latent component can be sampled independently. In a two-dimensional latent space, a sample might be $[0.5,-1.2]$. The trained decoder transforms this vector into an output probability distribution.

Varying individual latent components and observing the generated results can reveal characteristics represented in the latent space. For facial images, changing a latent component may affect facial orientation or expression.

However, statistical independence under the prior does not imply semantic independence in the learned representation. A single latent dimension may influence multiple observable characteristics simultaneously.

### The Decoder as a Conditional Probability Model

A probabilistic decoder does not simply transform a latent vector into a fixed observation. It computes the parameters of a distribution from which observations can be generated.

This process is known as probability parameterization:

```math
p_{\theta}(x\mid z)
=
p(x;g(z;\theta))
```

The neural network $g$ maps the latent variable $z$ to the parameters of the output distribution. Although the learned network parameters $\theta$ remain fixed during generation, different latent variables produce different output distributions.

The distribution family depends on the type of data being modeled.

| Decoder | Data type | Distribution parameters |
|---|---|---|
| Gaussian | Continuous data | Mean and covariance |
| Bernoulli | Binary data | Probability of each element being 1 |
| Categorical | Categorical data | Probability of each category |

#### Gaussian Output Distribution

For continuous observations such as temperature or sensor measurements, the decoder can parameterize a Gaussian distribution:

```math
p_{\theta}(x\mid z)
=
\mathcal{N}(x;\mu_{\theta}(z),\Sigma_{\theta}(z))
```

The mean vector $\mu_{\theta}(z)$ determines the center of the distribution, while the covariance matrix $\Sigma_{\theta}(z)$ describes variability and relationships between output components.

The covariance may be fixed or restricted to a diagonal structure to simplify implementation.

#### Bernoulli Output Distribution

For binary observations, the decoder can predict the probability that each output element equals 1.

Assuming conditional independence between the $D$ binary components given $z$, the output distribution becomes:

```math
p_{\theta}(x\mid z)
=
\prod_{i=1}^{D}
\beta_i(z)^{x_i}
(1-\beta_i(z))^{1-x_i}
```

Here, $\beta_i(z)$ is the probability that the $i$-th output element equals 1. A sigmoid function is commonly used to convert neural network outputs into valid probabilities.

#### Categorical Output Distribution

For observations represented by one of $K$ categories, the decoder can define a categorical distribution:

```math
p_{\theta}(x\mid z)
=
\prod_{i=1}^{K}
\gamma_i(z)^{x_i}
```

The observation $x$ is represented as a one-hot vector, and $\gamma_i(z)$ is the probability of selecting category $i$.

A softmax function is commonly used to produce category probabilities that sum to 1.

Despite their different distribution families, these decoders share the same mechanism: a neural network computes the parameters of a conditional probability distribution from a latent variable.

### Deterministic Reconstruction Versus Stochastic Generation

Once the decoder has defined an output distribution, there are two ways to obtain an output.

**Deterministic reconstruction** uses the expected value of the conditional distribution:

```math
\hat{x}
=
\mathbb{E}_{p_{\theta}(x\mid z)}[x]
```

**Stochastic generation** samples an observation from that distribution:

```math
\hat{x}\sim p_{\theta}(x\mid z)
```

The distinction depends on the distribution family:

| Distribution | Expected value | Possible sampled output |
|---|---|---|
| Gaussian | $10$ | $9.8$ or $10.3$ |
| Bernoulli | $0.8$ | $1$ with probability 80%, or $0$ with probability 20% |
| Categorical | $[0.1,0.7,0.2]$ | $[0,1,0]$ |

For a Gaussian distribution with mean $10$ and standard deviation $0.5$, the mean provides a representative continuous value, while sampling introduces variation around that value.

For Bernoulli image outputs, displaying the expected values can produce a grayscale-looking image even though actual samples contain only binary pixel values.

Similarly, the expectation of a categorical distribution is a probability vector, whereas a sampled observation selects a single category.

Deterministic reconstruction is deterministic only when the latent variable $z$ is fixed. If the encoder samples different latent variables for the same input, the reconstructed output can vary even when the decoder returns its conditional mean.

During training, sampling an observation from the decoder is unnecessary. The log-likelihood of the actual observed data can be evaluated directly under the predicted output distribution.

### Modeling Dependencies Through Shared Latent Variables

A simple conditional output distribution can still represent dependencies between observed components through a shared latent variable.

Consider a Gaussian decoder with two continuous output components. Its mean vector is:

```math
\mu(z)
=
\begin{bmatrix}
\mu_1(z)\\
\mu_2(z)
\end{bmatrix}
```

Its diagonal covariance matrix is:

```math
\Sigma(z)
=
\begin{bmatrix}
\sigma_1^2(z)&0\\
0&\sigma_2^2(z)
\end{bmatrix}
```

For a fixed $z$, the two output components are conditionally independent.

However, changing $z$ can change both conditional means and variances simultaneously. After marginalizing over the latent variable, dependencies can therefore emerge between the observed components.

This distinction between conditional independence and marginal dependence explains how a latent variable model can represent relationships between observed elements even when its conditional output distribution has a relatively simple structure.

### Why Generative Learning Requires Latent Inference

Sampling from the prior is sufficient when generating new observations. Training is more difficult because an existing observation is given, and the model must determine which latent variables explain it.

The marginal likelihood can be written as an expectation under the prior:

```math
p_{\theta}(x)
=
\mathbb{E}_{z\sim p(z)}
[p_{\theta}(x\mid z)]
```

A direct Monte Carlo approximation draws independent latent samples:

```math
z_i\sim p(z)
```

The marginal likelihood is then approximated by:

```math
p_{\theta}(x)
\approx
\frac{1}{N}
\sum_{i=1}^{N}
p_{\theta}(x\mid z_i)
```

The limitation is that samples drawn from the prior may contribute very little to the likelihood of a particular observation.

For example, when evaluating an image of the digit 7, latent variables associated with digits 0 or 3 may make negligible contributions to the estimate.

As latent dimensionality increases and the regions explaining an observation become relatively narrow, obtaining enough informative samples can become computationally expensive. The resulting Monte Carlo estimate may also exhibit substantial variability.

A more informative distribution is the posterior over latent variables:

```math
p_{\theta}(z\mid x)
=
\frac{
p(z)p_{\theta}(x\mid z)
}{
p_{\theta}(x)
}
```

Unfortunately, evaluating this posterior requires the same difficult marginal likelihood calculation.

VAE addresses this problem by learning a tractable approximate posterior:

```math
q_{\phi}(z\mid x)
\approx
p_{\theta}(z\mid x)
```

The variational encoder is therefore not merely a mechanism for injecting randomness into latent representations. It learns to identify latent variables that are likely to explain the current observation.

Samples from this approximate posterior cannot simply replace prior samples in the original Monte Carlo expectation, because the two expectations are taken under different distributions.

Instead, VAE jointly learns the approximate posterior and the generative model by maximizing the Evidence Lower Bound (ELBO):

```math
\mathcal{L}(x;\theta,\phi)
=
\mathbb{E}_{z\sim q_{\phi}(z\mid x)}
[\log p_{\theta}(x\mid z)]
-
D_{\mathrm{KL}}\left[
q_{\phi}(z\mid x)\,\|\,p(z)
\right]
```

The objective satisfies:

```math
\mathcal{L}(x;\theta,\phi)
\leq
\log p_{\theta}(x)
```

The expected log-likelihood encourages the decoder to explain observed data, while the KL divergence connects the inferred latent distributions to the prior used during generation.

### Amortized Inference and Distribution Parameterization

Traditional variational inference can optimize separate variational parameters for each observation. Repeating this optimization across a large dataset introduces considerable computational cost.

VAE instead learns a shared inference network that predicts approximate posterior parameters directly from observations.

The distinction can be expressed as:

```math
\text{Traditional VI:}\quad q_{\phi_x}(z)
```

```math
\text{Amortized VI:}\quad q_{\phi}(z\mid x)
```

Traditional variational inference optimizes observation-specific parameters $\phi_x$. Amortized inference learns shared parameters $\phi$ and computes the approximate posterior for a new observation through a neural network forward pass.

The variational encoder implements this relationship:

```math
q_{\phi}(z\mid x)
=
q(z;f(x;\phi))
```

The network $f$ computes the parameters of the approximate posterior.

For a one-dimensional Gaussian latent variable, the encoder defines:

```math
q_{\phi}(z\mid x)
=
\mathcal{N}
(z;\mu_{\phi}(x),\sigma_{\phi}^{2}(x))
```

Although the encoder produces two values, a mean and a variance, the latent variable itself remains one-dimensional. These outputs describe its probability distribution rather than two separate latent dimensions.

The decoder receives a latent variable sampled from that distribution.

### Training and Generation Follow Different Probability Paths

The probabilistic architecture of VAE revolves around three distributions:

| Distribution | Role |
|---|---|
| $p(z)$ | Prior for sampling new latent variables |
| $q_{\phi}(z\mid x)$ | Approximate posterior for inferring latent variables from observations |
| $p_{\theta}(x\mid z)$ | Conditional distribution for generating observations |

#### Training: Inference Followed by Reconstruction

Training begins with an observed data point and uses both the encoder and decoder.

```math
x
\xrightarrow{\mathrm{Encoder}}
q_{\phi}(z\mid x)
\xrightarrow{\mathrm{Sampling}}
z
\xrightarrow{\mathrm{Decoder}}
p_{\theta}(x\mid z)
```

The training procedure consists of the following steps:

1. Compute the approximate posterior parameters from the observed input.
2. Sample a latent variable from the approximate posterior.
3. Pass the sampled latent variable to the decoder.
4. Evaluate the observed data's log-likelihood and the KL divergence.
5. Update the encoder and decoder parameters jointly to increase the ELBO.

In a typical Gaussian VAE, the reparameterization trick allows gradients to propagate through the latent sampling process to the encoder.

#### Generation: Prior Sampling Followed by Decoding

Generating new data does not require an existing observation. Consequently, the encoder is unnecessary during this process.

```math
p(z)
\xrightarrow{\mathrm{Sampling}}
z
\xrightarrow{\mathrm{Decoder}}
p_{\theta}(x\mid z)
\xrightarrow{\mathrm{Sampling}}
\hat{x}
```

The generation procedure is:

1. Sample a new latent variable from the standard Gaussian prior.
2. Use the trained decoder to compute the corresponding output distribution.
3. Sample a new observation from that distribution or use its representative value, depending on the intended purpose.

The key difference is the origin of the latent variable. During training and reconstruction, it is obtained from the observation-dependent approximate posterior. During unconditional generation, it is sampled directly from the prior.

### What Makes VAE a Probabilistic Generative Model?

The generative capability of VAE arises from the coordination of three mechanisms: probabilistic latent inference, prior regularization, and conditional probability modeling.

The encoder learns which latent variables explain observed data. The decoder learns how observations are distributed given those variables. Prior regularization connects the inferred latent distributions to a common distribution that can be sampled without access to the original data.

This architecture extends an autoencoder beyond reconstruction while retaining important limitations:

- Prior regularization encourages latent continuity and completeness but does not guarantee meaningful generation at every latent position.
- Independent prior components do not guarantee semantically independent latent representations.
- Conditional independence between output components does not imply independence in the marginal data distribution.
- Direct marginal likelihood estimation through prior sampling can be computationally expensive and highly variable.
- Excessive emphasis on prior matching can eliminate information needed to distinguish observations.

VAE probabilistic generation is therefore not simply the process of decoding random vectors. It is the result of learning a conditional generative model and organizing its latent space so that samples from a predefined prior can be transformed into meaningful new observations.`

---

<a id="section-6"></a>
## 6. Output Distribution Decoder Design

### Output Distribution and Decoder Design

A VAE decoder is a neural network that defines a conditional probability distribution over data given a latent variable. Rather than producing a single fixed output, it determines which observations are possible and how much probability or probability density each observation receives.

For example, generated images of a smiling face may share the same expression and orientation while differing in brightness and individual pixel values. A probability distribution allows the decoder to preserve common characteristics while representing variation in finer details.

### Probability Parameterization

In a conventional deterministic autoencoder, passing the same latent variable $z$ to the decoder always produces the same output. Although this is sufficient for deterministic reconstruction, it does not explicitly represent multiple possible observations associated with the same latent representation.

A VAE decoder instead parameterizes a conditional distribution:

```math
p_{\theta}(x\mid z)=p(x;g(z;\theta))
```

Here:

- $z$ is the latent variable representing underlying data characteristics.
- $\theta$ contains the trainable parameters of the decoder neural network.
- $g(z;\theta)$ computes the parameters of the output distribution.
- $p_{\theta}(x\mid z)$ is the conditional distribution of the observed data given the latent variable.

This approach is known as **probability parameterization**.

The neural network parameters $\theta$ and the distribution parameters $g(z;\theta)$ serve different purposes. The former determine how the network performs its computation, while the latter determine the properties of the resulting distribution, such as its mean, variance, or category probabilities.

The decoder network itself can remain deterministic. For a fixed $z$, it can consistently produce the same distribution parameters while allowing different observations to be generated through sampling.

### Choosing an Output Distribution

The output distribution must match the range and structure of the data being modeled. Continuous measurements, binary observations, and mutually exclusive categories require different probability distributions and decoder output structures.

#### Gaussian Decoder: Continuous Data

A Gaussian distribution is suitable for continuous observations such as temperature and sensor measurements.

Its mean determines the center of the distribution, while its variance determines the spread around that center. For example, a temperature distribution with a mean of 20 and a variance of 4 has a standard deviation of 2. Increasing the variance while keeping the mean fixed produces a wider range of possible observations.

For multidimensional continuous data, the decoder parameterizes a multivariate Gaussian distribution using a mean vector and a covariance matrix:

```math
g(z;\theta)=(\boldsymbol{\mu}(z),\boldsymbol{\Sigma}(z))
```

```math
p_{\theta}(x\mid z)=\mathcal{N}(x;\boldsymbol{\mu}(z),\boldsymbol{\Sigma}(z))
```

The mean vector $\boldsymbol{\mu}(z)$ specifies the center of each output dimension. The covariance matrix $\boldsymbol{\Sigma}(z)$ describes individual variances and relationships between output dimensions.

Different latent variables can therefore produce distributions with different centers, spreads, and covariance structures.

#### Bernoulli Decoder: Binary Data

A Bernoulli distribution is appropriate when each observation can take only one of two values: 0 or 1.

Using a Gaussian distribution directly for binary observations would allow invalid values such as 0.3 or 1.2. A Bernoulli distribution avoids this problem by assigning probability mass exclusively to the two valid outcomes.

Its probability mass function is:

```math
p(x;\beta)=\beta^x(1-\beta)^{1-x},
\qquad x\in\{0,1\}
```

The parameter $\beta$ represents the probability that the outcome is 1. The probability of observing 0 is $1-\beta$.

Because a neural network can produce arbitrary real-valued outputs, the decoder must transform those outputs into valid probability parameters. A sigmoid function provides this transformation:

```math
\beta=\operatorname{sigmoid}(a)=\frac{1}{1+e^{-a}}
```

Here, $a$ is the raw neural network output. When $a=0$, the resulting probability is $\beta=0.5$. Increasing $a$ raises the probability of observing 1, while decreasing it raises the probability of observing 0.

Consider an image containing 784 binary pixels. The decoder produces a 784-dimensional probability vector, with each element representing the probability that its corresponding pixel is 1.

Assuming that the output dimensions are conditionally independent given $z$, the decoder defines the joint distribution as:

```math
g(z;\theta)=\boldsymbol{\beta}(z)
```

```math
p_{\theta}(x\mid z)=\prod_{i=1}^{D}\operatorname{Bern}(x_i;\beta_i(z))
```

Here, $D$ is the number of output dimensions, and $\beta_i(z)$ is the probability that the $i$-th output equals 1.

The decoder produces probabilities, but observations sampled from the resulting distribution consist exclusively of binary values.

#### Categorical Decoder: Mutually Exclusive Categories

A categorical distribution is appropriate when an observation must belong to exactly one of several categories.

Consider an observation that must be either red, green, or blue. Applying independent Bernoulli distributions to the three categories could select multiple colors simultaneously or fail to select any color. Neither outcome satisfies the requirement that exactly one category be selected.

A categorical distribution represents the selection probabilities of $K$ categories using a probability vector:

```math
\boldsymbol{\gamma}=(\gamma_1,\ldots,\gamma_K)
```

The probabilities must satisfy:

```math
\gamma_i\geq 0,\qquad \sum_{i=1}^{K}\gamma_i=1
```

Applying sigmoid independently to each output does not guarantee that their sum equals 1. A categorical decoder therefore typically uses the softmax function:

```math
\gamma_i=\frac{e^{a_i}}{\sum_{j=1}^{K}e^{a_j}}
```

The value $a_i$ is the score computed by the neural network for category $i$. Equal scores produce equal selection probabilities, while a relatively higher score increases the probability of selecting its corresponding category.

The resulting decoder distribution is:

```math
g(z;\theta)=\boldsymbol{\gamma}(z)
```

```math
p_{\theta}(x\mid z)=\operatorname{Cat}(x;\boldsymbol{\gamma}(z))
```

Gaussian, Bernoulli, and categorical decoders share the same underlying mechanism: they transform latent variables into distribution parameters. Their differences arise from the mathematical structure and constraints of the data they represent.

### Distribution Parameters, Expectations, and Samples

The parameters computed by a decoder should not be confused with the observations generated from its output distribution.

A probability distribution describes possible outcomes and their likelihoods. Sampling selects an actual outcome according to that distribution. An expectation, by contrast, describes its probability-weighted average.

#### Bernoulli Expectation

Suppose a Bernoulli decoder assigns a probability of 0.8 to a particular pixel being 1. Every sampled pixel is either 0 or 1, but the average of sufficiently many independent samples approaches 0.8.

The expectation of a Bernoulli random variable is:

```math
\mathbb{E}[X]=1\cdot\beta+0\cdot(1-\beta)=\beta
```

The probability parameter is therefore also the expected value of the binary observation. However, that expected value need not be a valid binary sample.

#### Categorical Expectation

For categorical observations, expectations can be expressed using one-hot encoding.

Suppose the probabilities of selecting red, green, and blue are 0.7, 0.2, and 0.1, respectively. An actual sample corresponds to one of the following vectors:

- Red: $(1,0,0)$
- Green: $(0,1,0)$
- Blue: $(0,0,1)$

The probability-weighted average of these vectors is $(0.7,0.2,0.1)$.

Consequently, the expectation of a categorical random variable represented as a one-hot vector is:

```math
\mathbb{E}[X]=\boldsymbol{\gamma}
```

The probability vector summarizes the distribution but is not itself a one-hot sample.

#### Gaussian Expectation

For Gaussian distributions, both expectations and individual samples are real-valued. The expectation corresponds to the mean, while samples can take different values around that mean according to the variance.

The distinction between an expectation and an actual observation is particularly important for binary and categorical data, where the expected value may not belong to the set of valid individual outcomes.

### Deterministic Reconstruction and Stochastic Generation

Once the decoder has defined an output distribution, there are two ways to obtain an output from it.

**Deterministic reconstruction** uses the expectation of the conditional distribution as a representative output:

```math
\hat{x}=\mathbb{E}_{p_{\theta}(x\mid z)}[x]
```

**Stochastic generation** samples an observation from the conditional distribution:

```math
\hat{x}\sim p_{\theta}(x\mid z)
```

For fixed latent variables and decoder parameters, deterministic reconstruction always produces the same representative value. Stochastic generation can produce different observations even when the latent variable remains unchanged.

| Data type | Output distribution | Expectation-based reconstruction | Sampling-based generation |
|---|---|---|---|
| Continuous | Gaussian | Mean vector $\boldsymbol{\mu}(z)$ | Continuous real-valued vector |
| Binary | Bernoulli | Probability vector $\boldsymbol{\beta}(z)$ | Vector containing zeros and ones |
| Categorical | Categorical | Probability vector $\boldsymbol{\gamma}(z)$ | One-hot vector representing one category |

For binary images, expectation-based reconstruction can resemble a grayscale image because the pixel values lie between 0 and 1. Generating an actual binary image requires sampling each pixel according to its Bernoulli probability.

The deterministic nature of expectation-based reconstruction applies only when $z$ is fixed. If the encoder samples latent variables from an approximate posterior, repeated reconstructions of the same input may differ because the sampled latent variables differ.

When generating new data, a latent variable selected from the prior distribution is passed to the decoder. Using the output expectation produces a representative observation, whereas sampling also incorporates the uncertainty expressed by the conditional output distribution.

### Gaussian Decoders with Diagonal Covariance

When modeling multiple continuous output dimensions, a Gaussian decoder must account for individual variances and potentially the relationships between dimensions.

For example, two sensor measurements that tend to increase or decrease together have positive covariance. If one tends to decrease as the other increases, their covariance is negative.

A covariance matrix represents these relationships:

- Diagonal elements contain the variances of individual output dimensions.
- Off-diagonal elements contain covariances between different output dimensions.

As the output dimensionality increases, the number of relationships that must be represented grows rapidly. A diagonal covariance structure reduces this burden by retaining individual variances while setting all off-diagonal covariances to zero.

#### Two-Dimensional Gaussian Decoder

Consider a decoder that receives one real-valued latent variable and generates two continuous output values:

```math
z\in\mathbb{R},\qquad x\in\mathbb{R}^{2}
```

Its mean vector is:

```math
\boldsymbol{\mu}(z)=
\begin{bmatrix}
\mu_1(z)\\
\mu_2(z)
\end{bmatrix}
```

Its diagonal covariance matrix is:

```math
\boldsymbol{\Sigma}(z)=
\begin{bmatrix}
\sigma_1^2(z)&0\\
0&\sigma_2^2(z)
\end{bmatrix}
```

The decoder computes four distribution parameters:

- $\mu_1(z)$: mean of the first output dimension.
- $\sigma_1^2(z)$: variance of the first output dimension.
- $\mu_2(z)$: mean of the second output dimension.
- $\sigma_2^2(z)$: variance of the second output dimension.

The means can take arbitrary real values, but the variances must be positive to define a nondegenerate Gaussian probability density. One implementation approach is to predict log-variances and apply the exponential function to obtain positive variances.

Suppose that, for a particular latent variable, the first output has a mean of 2 and a variance of 0.25, while the second has a mean of 5 and a variance of 1.

Their standard deviations are 0.5 and 1, respectively. The second output therefore exhibits a wider spread around its mean.

- **Deterministic reconstruction:** Always returns the mean vector $(2,5)$ for the fixed latent variable.
- **Stochastic generation:** Can produce different observations, such as $(2.3,4.1)$ or $(1.8,5.7)$.

The mean determines the center of generated observations, while the variance controls their spread. Changing the variance does not alter an expectation-based reconstruction when the mean remains fixed, but it changes the variability of sampled observations.

#### Conditional Independence and Density Factorization

For a multivariate Gaussian distribution, a diagonal covariance matrix implies independence between its dimensions. In a VAE decoder, this independence is conditional on the latent variable because the distribution parameters depend on $z$.

The conditional probability density can therefore be factorized as:

```math
p_{\theta}(x\mid z)=\prod_{i=1}^{D}\mathcal{N}(x_i;\mu_i(z),\sigma_i^2(z))
```

Here, $D$ is the output dimensionality, while $\mu_i(z)$ and $\sigma_i^2(z)$ specify the mean and variance of the $i$-th dimension.

Each conditional density can be evaluated independently, allowing the joint density to be computed efficiently.

Diagonal covariance also substantially reduces the number of covariance parameters required by the decoder.

| Covariance structure | Number of covariance parameters | Relationships represented |
|---|---:|---|
| Full covariance | $D(D+1)/2$ | Individual variances and pairwise covariances |
| Diagonal covariance | $D$ | Individual variances only |

For an output dimensionality of 100, the number of values required to represent the covariance matrix decreases from 5,050 to 100.

This reduction is particularly important for high-dimensional observations such as images.

#### Conditional Independence Does Not Imply Marginal Independence

A diagonal covariance decoder does not necessarily generate data whose dimensions are independent overall.

Consider a latent variable representing an environmental condition that affects two sensors. As the latent variable changes, the predicted means of both sensors may increase or decrease together.

Although the sensor measurements are independent for a fixed $z$, dependencies can emerge when observations generated from different latent variables are considered together.

A shared latent representation can therefore capture relationships between output dimensions while retaining a computationally efficient conditional distribution.

The limitation is that diagonal covariance cannot directly represent dependencies between output dimensions that remain after conditioning on $z$. Full covariance can represent such conditional relationships, but requires substantially more covariance parameters.

### Output Distributions and the Learning Loss

The choice of output distribution determines not only how observations are generated but also how the decoder evaluates observed data during training.

Consider a binary pixel whose observed value is 1. A decoder assigning a probability of 0.6 to that outcome makes a different prediction from one assigning a probability of 0.99. Both distributions might produce the same sampled value of 1, but they assign different probabilities to the observed data.

Evaluating the distribution itself preserves this distinction.

The negative log-likelihood (NLL) measures how much probability or probability density the decoder assigns to an observation:

```math
\ell_{\mathrm{NLL}}(x,z)=-\log p_{\theta}(x\mid z)
```

Assigning higher probability or probability density to the observed data reduces the negative log-likelihood. Assigning lower probability or density increases it.

Expectation-based reconstruction and likelihood-based training therefore serve different purposes. Reconstruction produces a representative observation, while likelihood evaluation measures how well the conditional distribution accounts for the observed data.

### Decoder Design Trade-offs

Designing a VAE decoder requires choosing a conditional probability distribution that respects the structure of the observations and determining how much dependence between output dimensions the distribution should represent.

Gaussian distributions accommodate continuous observations, Bernoulli distributions represent binary outcomes, and categorical distributions enforce mutually exclusive category selection. For multidimensional Gaussian outputs, diagonal covariance offers computational efficiency at the expense of directly modeling residual conditional dependencies.

These design decisions jointly determine the validity and diversity of generated observations, the expressive capacity of the output distribution, computational cost, and the likelihood-based learning loss.`

---

<a id="section-7"></a>
## 7. Vae Architecture Training Generation

### VAE Architecture, Training, and Generation

A Variational Autoencoder (VAE) connects an encoder and a decoder to jointly learn latent representations and probabilistic generation rules. The encoder estimates a probability distribution over latent variables for an observed input, while the decoder constructs a probability distribution over possible observations from a sampled latent variable.

Consider a simple architecture that represents two continuous input values, $x_1$ and $x_2$, using a single continuous latent variable $z$. This architecture illustrates how the encoder, latent sampling, decoder, and training objective work together.

### Overall Architecture

Unlike a deterministic autoencoder, which maps an input to a fixed latent representation, a VAE represents each input through a probability distribution.

Its architecture consists of three main components:

- **Encoder:** Computes the parameters of an approximate posterior distribution.
- **Latent sampling:** Selects a latent variable from that distribution.
- **Decoder:** Constructs a conditional probability distribution over the observed data.

#### Encoder: Constructing the Latent Distribution

The encoder receives observed data $x$ and approximates the posterior distribution of the latent variable $z$. Because the true posterior is difficult to compute directly, a neural network parameterized by $\phi$ constructs an approximate posterior.

For a single continuous latent variable, the encoder can parameterize a Gaussian distribution:

```math
q_\phi(z\mid x)=\mathcal{N}\left(z;\mu_z(x),\sigma_z^2(x)\right)
```

A latent variable is then sampled from this distribution:

```math
z\sim q_\phi(z\mid x)
```

The notation represents the following quantities:

- $x$: Observed data consisting of two input values, $x_1$ and $x_2$.
- $\phi$: Trainable parameters of the encoder.
- $\mu_z(x)$: Mean of the latent distribution.
- $\sigma_z^2(x)$: Variance of the latent distribution.

For example, suppose the encoder predicts a mean of 2 and a variance of 0.25 for a particular input. The resulting Gaussian distribution has a standard deviation of 0.5, and sampled latent values might include 1.8 or 2.3.

The same input produces the same distribution parameters, but the sampled latent variable can differ between forward passes.

#### Decoder: Constructing the Output Distribution

The decoder receives the sampled latent variable $z$ and constructs the conditional distribution $p_\theta(x\mid z)$, where $\theta$ denotes the trainable decoder parameters.

For two continuous output dimensions, a Gaussian decoder can represent the output distribution using a mean vector and a covariance matrix:

```math
p_\theta(x\mid z)=\mathcal{N}\left(x;\boldsymbol{\mu}_\theta(z),\boldsymbol{\Sigma}_\theta(z)\right)
```

The mean vector is

```math
\boldsymbol{\mu}_\theta(z)=
\begin{bmatrix}
\mu_1(z)\\
\mu_2(z)
\end{bmatrix}
```

Using a diagonal covariance structure simplifies the distribution:

```math
\boldsymbol{\Sigma}_\theta(z)=
\begin{bmatrix}
\sigma_1^2(z)&0\\
0&\sigma_2^2(z)
\end{bmatrix}
```

The decoder therefore computes four distribution parameters from a single latent variable:

- $\mu_1(z)$: Mean of the first output dimension.
- $\mu_2(z)$: Mean of the second output dimension.
- $\sigma_1^2(z)$: Variance of the first output dimension.
- $\sigma_2^2(z)$: Variance of the second output dimension.

With diagonal covariance, the two output dimensions are conditionally independent given a fixed $z$. However, both distributions depend on the same latent variable. Consequently, the two dimensions are not necessarily independent across the overall generated data distribution.

Although both neural networks compute distribution parameters, they serve different purposes. The encoder performs probabilistic inference from observations to latent variables, whereas the decoder defines a probabilistic generation rule from latent variables to observations.

### Training: Joint Optimization of the Encoder and Decoder

Training uses observed data to improve both the latent representation and the decoder's ability to explain that data.

The encoder and decoder are optimized jointly because reconstruction performance depends on both networks. An encoder that fails to capture relevant information limits reconstruction quality, while a decoder that cannot translate latent representations into appropriate output distributions also produces poor reconstructions.

#### Forward Pass and Reconstruction

The training forward pass follows this sequence:

```math
x\xrightarrow{\mathrm{Encoder}}
q_\phi(z\mid x)
\xrightarrow{\mathrm{Sampling}}
z
\xrightarrow{\mathrm{Decoder}}
p_\theta(x\mid z)
\longrightarrow\hat{x}
```

The process consists of four stages:

1. **Encoding:** Compute the approximate posterior parameters from the observed input $x$.
2. **Latent sampling:** Sample a latent variable $z$ from the approximate posterior.
3. **Decoding:** Construct the conditional output distribution from $z$.
4. **Reconstruction:** Obtain a representative reconstruction from the expected value of the output distribution.

For a Gaussian decoder, the mean vector provides a representative reconstruction:

```math
\hat{x}=\mathbb{E}_{p_\theta(x\mid z)}[x]
=\boldsymbol{\mu}_\theta(z)
```

Suppose the decoder predicts output means of 3 and 7. The representative reconstruction is then $(3,7)$.

For a fixed latent variable, this mean-based reconstruction is deterministic. Nevertheless, the complete reconstruction process remains stochastic because the encoder's approximate posterior is sampled before decoding.

#### Joint Training Objective

The VAE training objective goes beyond minimizing the difference between an original input and its representative reconstruction.

The decoder must assign high probability or probability density to observed data. At the same time, the encoder's approximate posterior must remain compatible with the prior distribution used during generation.

For example, suppose the encoder represents most observations using latent values near 10, while the prior distribution produces values primarily near 0. During generation, the decoder may receive latent values from regions that it has not sufficiently learned to decode.

The Evidence Lower Bound (ELBO) combines these two training requirements:

```math
\mathcal{L}(x;\theta,\phi)
=
\mathbb{E}_{z\sim q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
-
D_{\mathrm{KL}}\left(
q_\phi(z\mid x)\,\|\,p(z)
\right)
```

The objective contains two components:

- **Expected log-likelihood:** Evaluates how well the decoder explains observed data using latent variables sampled from the approximate posterior.
- **KL divergence:** Measures the discrepancy between the approximate posterior and the prior, regularizing the latent representation.

The expected log-likelihood encourages accurate probabilistic reconstruction, while the KL divergence encourages compatibility between the latent distributions encountered during training and generation.

The ELBO is a lower bound on the log-likelihood of the observed data. Training maximizes the ELBO or, equivalently, minimizes its negative as a loss function.

#### Backpropagation Through Latent Sampling

After evaluating the training objective, backpropagation updates both the encoder parameters $\phi$ and the decoder parameters $\theta$.

However, the stochastic sampling operation between the two networks creates a difficulty. Directly sampling a latent variable from the approximate posterior makes it difficult to propagate gradients through the sampling operation to the encoder's predicted mean and variance.

The reparameterization trick addresses this problem by separating randomness into an auxiliary random variable and expressing the sampled latent variable as a differentiable transformation.

This allows gradients to reach the encoder while preserving the stochastic nature of the latent representation.

Training repeatedly performs the following operations:

1. Compute the approximate posterior.
2. Obtain a latent sample through reparameterization.
3. Construct the decoder's output distribution.
4. Evaluate the training objective.
5. Backpropagate gradients.
6. Update the encoder and decoder parameters.

Through these repeated operations, the two networks jointly learn latent representations and probabilistic generation rules.

### Generation from the Prior Distribution

Once training is complete, a VAE can generate new observations without receiving an original input.

Instead of using the encoder to construct an approximate posterior, the generation process samples latent variables directly from a prior distribution.

#### Sampling the Latent Variable

A common choice is the standard normal prior:

```math
p(z)=\mathcal{N}(z;0,I)
```

A latent variable is sampled directly from this distribution:

```math
z\sim p(z)
```

Here, $I$ denotes the identity matrix, whose diagonal elements are 1 and whose off-diagonal elements are 0.

In the single-latent-variable architecture, this corresponds to a Gaussian distribution with mean 0 and variance 1. Possible sampled latent values include 0.4 and -1.2.

The encoder is not required because the latent variable comes from the prior rather than an observed input.

#### Decoding and Sampling New Observations

The sampled latent variable is passed to the trained decoder, which constructs the conditional output distribution. New observations are obtained by sampling from that distribution.

The complete generation process is

```math
p(z)
\xrightarrow{\mathrm{Sampling}}
z
\xrightarrow{\mathrm{Decoder}}
p_\theta(x\mid z)
\xrightarrow{\mathrm{Sampling}}
x_{\mathrm{new}}
```

The generated observation follows

```math
x_{\mathrm{new}}\sim p_\theta(x\mid z)
```

For the Gaussian decoder with diagonal covariance, the two output dimensions can be sampled independently given $z$:

```math
x_1^{\mathrm{new}}\sim
\mathcal{N}\left(\mu_1(z),\sigma_1^2(z)\right)
```

```math
x_2^{\mathrm{new}}\sim
\mathcal{N}\left(\mu_2(z),\sigma_2^2(z)\right)
```

Suppose that, for a particular latent variable, the decoder predicts output means of 3 and 7, with standard deviations of 0.5 and 1, respectively.

There are two ways to obtain an output:

| Output method | Possible results |
|---|---|
| Use the distribution mean | $(3,7)$ |
| Sample from the output distribution | $(2.8,7.6)$, $(3.4,6.5)$, $(3.1,7.2)$ |

Using the mean produces the same representative output for a fixed latent variable. Sampling from the output distribution produces different observations while preserving the distribution parameters predicted by the decoder.

#### Two Sources of Randomness

The generation process contains two distinct sources of randomness:

- **Latent sampling:** Selecting different values of $z$ from the prior can change the output distribution itself.
- **Output sampling:** Selecting different observations from the same conditional distribution introduces variability even when $z$ remains fixed.

This distinction separates variation associated with the latent representation from variation represented by the decoder's conditional output distribution.

#### Prior Compatibility and Generation Limitations

The KL divergence term applied during training reduces the mismatch between the encoder's approximate posterior and the prior distribution.

This regularization helps reduce the likelihood that prior samples fall into latent regions that the decoder has not sufficiently learned to handle.

However, it does not guarantee that every latent variable sampled from the prior will produce meaningful data. Compatibility with the prior supports generation but does not ensure the quality of every generated observation.

### Training vs. Generative Inference

Training and generative inference use the same decoder architecture but differ in their objectives, sources of latent variables, and parameter updates.

| Aspect | Training | Generative inference |
|---|---|---|
| Objective | Learn latent representations and generation rules | Generate new observations |
| Original input | Requires observed data $x$ | No original input required |
| Neural networks | Encoder and decoder | Trained decoder only |
| Latent variable source | Approximate posterior $q_\phi(z\mid x)$ | Prior distribution $p(z)$ |
| Output distribution usage | Evaluate observed-data log-likelihood and compute representative reconstructions | Sample new observations or compute representative outputs |
| Parameter updates | Jointly optimize $\phi$ and $\theta$ | Keep trained $\theta$ fixed |

During training, the encoder infers latent representations from actual observations, and the decoder learns to explain those observations through conditional probability distributions. Both networks are updated using a shared objective.

During generative inference, the learned generation rules are already available. Latent variables are sampled from the prior and passed directly to the decoder without updating neural network parameters.

The central architectural principle of a VAE is the integration of probabilistic inference and probabilistic generation within a single training framework. Joint optimization connects observation-dependent latent representations to a prior-compatible generation process, allowing the trained decoder to produce new data independently of the encoder and original observations.`

---

<a id="section-8"></a>
## 8. Vae Objective Reparameterization

### VAE Objective and the Reparameterization Trick

A Variational Autoencoder (VAE) learns to reconstruct observed data while organizing its latent space for probabilistic generation. These two goals are combined into a single training objective through the Evidence Lower Bound (ELBO). The reparameterization trick makes this objective differentiable with respect to the encoder parameters despite the stochastic sampling of latent variables.

Accurately reconstructing a handwritten digit does not necessarily mean that a model can generate meaningful new handwritten digits. The latent representation must preserve input-specific information while remaining compatible with a prior distribution from which new latent variables can be sampled.

### From the ELBO to the VAE Loss

The encoder constructs an approximate posterior distribution $q_\phi(z\mid x)$ for the latent variable $z$ given an observation $x$. The decoder defines the conditional observation distribution $p_\theta(x\mid z)$.

Here, $\phi$ and $\theta$ represent the trainable parameters of the encoder and decoder, respectively.

The marginal likelihood of an observation integrates over all possible latent variables:

```math
p_\theta(x)
=
\int p_\theta(x\mid z)p(z)\,dz
```

This integral is generally difficult to evaluate exactly when the latent space is high-dimensional and the decoder is a complex neural network. Instead of directly maximizing the log marginal likelihood, the VAE maximizes the ELBO:

```math
\mathrm{ELBO}(x,\theta,\phi)
=
\mathbb{E}_{z\sim q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
-
D_{\mathrm{KL}}[q_\phi(z\mid x)\|p(z)]
```

The ELBO provides a lower bound on the log marginal likelihood:

```math
\log p_\theta(x)
\geq
\mathrm{ELBO}(x,\theta,\phi)
```

Its two components serve complementary purposes:

- **Expected log-likelihood:** Measures how well the decoder explains the observed data on average using latent variables sampled from the approximate posterior.
- **KL divergence:** Regularizes the latent representation by measuring the discrepancy between the approximate posterior and the prior.

Since neural network optimization typically minimizes a loss function, the VAE uses the negative ELBO:

```math
\mathcal{L}_{\mathrm{VAE}}(x,\theta,\phi)
=
-\mathrm{ELBO}(x,\theta,\phi)
```

The resulting objective consists of two losses:

```math
\mathcal{L}_{\mathrm{VAE}}
=
\mathcal{L}_{\mathrm{KL}}
+
\mathcal{L}_{\mathrm{recon}}
```

The KL loss is defined as:

```math
\mathcal{L}_{\mathrm{KL}}(x,\phi)
=
D_{\mathrm{KL}}[q_\phi(z\mid x)\|p(z)]
```

The reconstruction loss is defined as:

```math
\mathcal{L}_{\mathrm{recon}}(x,\theta,\phi)
=
-\mathbb{E}_{z\sim q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
```

Minimizing reconstruction loss alone may produce accurate reconstructions without ensuring meaningful generation from the prior. Conversely, minimizing KL loss alone encourages identical posterior distributions across inputs, making it difficult to preserve their individual characteristics.

Jointly minimizing both terms allows the model to retain reconstruction-relevant information while regularizing the latent distributions toward the prior.

### Computing the KL Loss

KL divergence measures the discrepancy between probability distributions. For Gaussian distributions, this discrepancy reflects differences in their means and covariances.

KL divergence is zero when the distributions are identical and positive when they differ. It is generally asymmetric, so reversing the order of the distributions can change its value.

#### Gaussian Latent Distributions

A standard VAE uses a fixed standard normal prior:

```math
p(z)=\mathcal{N}(z;0,I)
```

The encoder constructs an input-dependent Gaussian approximate posterior:

```math
q_\phi(z\mid x)
=
\mathcal{N}(z;\mu_\phi(x),\Sigma_\phi(x))
```

where:

- $\mu_\phi(x)$ is the posterior mean vector.
- $\Sigma_\phi(x)$ is the posterior covariance matrix.
- $I$ is the identity matrix.

When both distributions are Gaussian with positive-definite covariance matrices, their KL divergence can be evaluated in closed form without numerical integration or stochastic sampling.

For two $K$-dimensional Gaussian distributions, the general expression is:

```math
D_{\mathrm{KL}}
[\mathcal{N}(\mu_0,\Sigma_0)\|
\mathcal{N}(\mu_1,\Sigma_1)]
=
\frac{1}{2}
\left(
\operatorname{tr}(\Sigma_1^{-1}\Sigma_0)
+
(\mu_1-\mu_0)^\top
\Sigma_1^{-1}
(\mu_1-\mu_0)
-
K
+
\log\frac{\det\Sigma_1}{\det\Sigma_0}
\right)
```

The expression uses the following quantities:

- $K$: Number of latent dimensions.
- $\mu_0,\mu_1$: Mean vectors of the two distributions.
- $\Sigma_0,\Sigma_1$: Positive-definite covariance matrices.
- $\operatorname{tr}$: Trace operation, which sums the diagonal elements of a matrix.
- $\det$: Determinant, which is related to the overall spread of a Gaussian distribution when applied to its covariance matrix.

For a standard normal prior, the prior mean is zero and its covariance matrix is the identity. Substituting these values simplifies the expression:

```math
D_{\mathrm{KL}}
[\mathcal{N}(\mu,\Sigma)\|\mathcal{N}(0,I)]
=
\frac{1}{2}
\left(
\operatorname{tr}(\Sigma)
+
\mu^\top\mu
-
K
-
\log\det\Sigma
\right)
```

The KL loss can therefore be computed directly from the posterior mean and covariance.

#### Diagonal Covariance and the Practical KL Formula

Modeling covariance between every pair of latent dimensions becomes increasingly expensive as the latent dimensionality grows. A standard VAE simplifies this computation by assuming that latent dimensions are conditionally independent given the input.

The posterior covariance matrix becomes diagonal:

```math
\Sigma_\phi(x)
=
\operatorname{diag}
(\sigma_1^2,\sigma_2^2,\ldots,\sigma_K^2)
```

Its trace is the sum of the individual variances:

```math
\operatorname{tr}(\Sigma)
=
\sum_{k=1}^{K}\sigma_k^2
```

Its determinant is their product:

```math
\det\Sigma
=
\prod_{k=1}^{K}\sigma_k^2
```

Here, $\sigma_k^2$ is the variance of the $k$-th latent dimension, while $\sigma_k$ is its standard deviation.

Substituting these relationships into the Gaussian KL divergence gives the commonly used VAE KL loss:

```math
\mathcal{L}_{\mathrm{KL}}(x,\phi)
=
\frac{1}{2}
\sum_{k=1}^{K}
\left(
\sigma_k^2(x;\phi)
+
\mu_k^2(x;\phi)
-
1
-
\log\sigma_k^2(x;\phi)
\right)
```

This expression replaces general matrix operations with calculations over individual latent dimensions.

Each term contributes to regularization:

- The squared mean term increases as the posterior mean moves away from zero.
- The variance term increases the loss when the posterior variance becomes excessively large.
- The negative log-variance term increases sharply as the variance approaches zero.

When every latent dimension has a mean of zero and a variance of one, the approximate posterior matches the standard normal prior, and the KL loss becomes zero.

For a one-dimensional latent distribution with unit variance:

- If $\mu=0$, the KL loss is $0$.
- If $\mu=2$, the KL loss is $2$.

However, the reconstruction objective may require input-dependent posterior distributions that differ from the prior. The KL loss regularizes these distributions rather than requiring every posterior to become identical to the prior.

An important computational advantage of this Gaussian formulation is that both the KL loss and its gradients can be evaluated without sampling latent variables.

### Monte Carlo Estimation of Reconstruction Loss

Unlike the Gaussian KL term, the reconstruction term generally requires estimating an expectation over latent samples.

Passing the same handwritten image through the encoder repeatedly produces the same approximate posterior distribution, but individual latent samples drawn from that distribution may differ. A single reconstruction therefore does not fully characterize the reconstruction ability of the posterior.

The reconstruction loss is the expected negative log-likelihood (NLL):

```math
\mathcal{L}_{\mathrm{recon}}(x,\theta,\phi)
=
\mathbb{E}_{z\sim q_\phi(z\mid x)}
[-\log p_\theta(x\mid z)]
```

Because a continuous latent distribution contains infinitely many possible values, evaluating the decoder for every latent variable is impractical.

Monte Carlo expectation estimation approximates this expectation using a finite number of independently sampled latent variables:

```math
z^{(l)}\sim q_\phi(z\mid x)
```

```math
\mathcal{L}_{\mathrm{recon}}(x,\theta,\phi)
\approx
-\frac{1}{L}
\sum_{l=1}^{L}
\log p_\theta(x\mid z^{(l)})
```

Here, $L$ is the number of latent samples drawn for one observation, and $z^{(l)}$ denotes the $l$-th sample.

The estimation procedure is:

1. Construct the approximate posterior using the encoder.
2. Independently draw $L$ latent samples from the posterior.
3. Pass each latent sample through the decoder.
4. Evaluate the negative log-likelihood of the observed data.
5. Average the resulting losses.

Increasing the number of samples generally reduces the variability of the estimate but requires additional decoder evaluations.

For computational efficiency, practical VAE training often uses $L=1$. Repeatedly processing training observations while drawing new latent samples enables stochastic optimization without evaluating many latent samples for every observation.

### The Reparameterization Trick

Estimating the reconstruction loss is only part of the training problem. The model must also compute gradients of that loss with respect to the encoder parameters.

Ordinary backpropagation relies on differentiable operations connected through the chain rule. Direct sampling from a distribution whose parameters depend on the encoder makes it difficult to construct an ordinary differentiable path from the sampled latent variable back to those parameters.

The original sampling structure can be represented as:

```text
Input x
|
v
Encoder
|
v
Posterior mean and variance
|
v
Stochastic sampling
|
v
Latent variable z
|
v
Decoder
|
v
Reconstruction loss
```

Suppose the encoder slightly changes the posterior mean and then draws another latent sample. Comparing the two samples alone does not distinguish the effect of the changed mean from the effect of newly sampled randomness.

The reparameterization trick addresses this problem by separating randomness from the trainable distribution parameters.

#### Separating Randomness from Trainable Parameters

Instead of directly sampling from the encoder's Gaussian posterior, first draw noise from a fixed standard normal distribution:

```math
\epsilon^{(l)}
\sim
\mathcal{N}(0,I)
```

Then construct the latent sample through a differentiable transformation:

```math
z^{(l)}
=
\mu_\phi(x)
+
\sigma_\phi(x)\odot\epsilon^{(l)}
```

where:

- $\epsilon^{(l)}$ is a standard normal noise vector sampled independently of the encoder parameters.
- $\mu_\phi(x)$ is the posterior mean vector.
- $\sigma_\phi(x)$ is the vector of posterior standard deviations.
- $\odot$ denotes element-wise multiplication.

The distinction between variance and standard deviation is essential. The noise must be multiplied by $\sigma_\phi(x)$, not $\sigma_\phi^2(x)$, to obtain the intended posterior variance.

The stochastic operation now occurs independently of the trainable parameters. The remaining multiplication and addition operations are differentiable.

#### Numerical Example

Consider a one-dimensional latent distribution with mean $3$ and standard deviation $2$. Its variance is $4$, so the intended posterior is $\mathcal{N}(3,4)$.

The reparameterized latent variable is:

```math
z=3+2\epsilon
```

For two possible noise samples:

- If $\epsilon=0.5$, then $z=3+2\times0.5=4$.
- If $\epsilon=-1$, then $z=3+2\times(-1)=1$.

Multiplying standard normal noise by $2$ gives it a standard deviation of $2$. Adding $3$ shifts its mean to $3$.

More generally, the conditional moments of each latent dimension remain:

```math
\mathbb{E}[z_k\mid x]
=
\mu_k(x)
```

```math
\operatorname{Var}(z_k\mid x)
=
\sigma_k^2(x)
```

The resulting conditional distribution is therefore:

```math
z\mid x
\sim
\mathcal{N}
\left(
\mu_\phi(x),
\operatorname{diag}(\sigma_\phi^2(x))
\right)
```

Reparameterization does not change the probability distribution of the latent variable. It changes the computational procedure used to obtain a sample from that distribution.

#### Restoring the Gradient Path

After reparameterization, the computational structure becomes:

```text
Input x
|
v
Encoder                  Standard normal distribution
|                                |
v                                v
Mean and standard deviation      Noise sample
|                                |
+---------------+----------------+
|
v
Differentiable transformation
|
v
Latent variable z
|
v
Decoder
|
v
Reconstruction loss
```

For a given noise sample, the latent variable is a differentiable function of the posterior mean and standard deviation.

The derivatives for each latent dimension are:

```math
\frac{\partial z_k}{\partial\mu_k}
=
1
```

```math
\frac{\partial z_k}{\partial\sigma_k}
=
\epsilon_k
```

Changes in the mean directly affect the latent variable, while changes in the standard deviation affect it according to the magnitude and sign of the sampled noise.

Returning to the numerical example, suppose $\epsilon=0.5$ and $\sigma=2$. Increasing the mean from $3$ to $3.1$ changes the latent variable from $4$ to $4.1$. With the noise held fixed, the effect of the mean adjustment is directly observable.

The chain rule connects these derivatives to the reconstruction loss, allowing gradients to propagate through the decoder and latent variable into the encoder.

```text
Reconstruction loss
|
v
Decoder gradients
|
v
Latent variable gradients
|
v
Mean and standard deviation gradients
|
v
Encoder gradients
```

Holding the noise fixed during differentiation does not mean using the same noise throughout training. A noise sample drawn during a forward pass is treated as a fixed input during its corresponding backward pass. Subsequent forward passes can draw new noise.

#### Monte Carlo Estimation vs. Reparameterization

These two techniques solve different problems within the same objective.

| Technique | Purpose |
|---|---|
| Monte Carlo estimation | Approximates the expected reconstruction loss using finitely many latent samples. |
| Reparameterization trick | Enables gradients of the sampled reconstruction loss to propagate into the encoder. |

Together, they allow the model to estimate reconstruction loss and its gradients while preserving a stochastic latent representation.

### Reconstruction Loss and the Observation Distribution

The reconstruction loss is determined by the probability distribution modeled by the decoder. It is not an arbitrary distance function between an input and its reconstruction.

When using one latent sample, the reconstruction term is approximated by:

```math
\mathcal{L}_{\mathrm{recon}}(x,\theta,\phi)
\approx
-\log p_\theta(x\mid z)
```

The specific form of this negative log-likelihood depends on whether the observations are continuous, binary, or categorical.

#### Gaussian Negative Log-Likelihood and Squared Error

For continuous observations such as temperature or sensor measurements, the decoder can define an isotropic Gaussian distribution:

```math
p_\theta(x\mid z)
=
\mathcal{N}(x;\mu_\theta(z),\tau^2I)
```

Assuming conditional independence and equal variance across observation dimensions, its probability density is:

```math
p_\theta(x\mid z)
=
\frac{1}{(2\pi\tau^2)^{D/2}}
\exp
\left(
-\frac{\|x-\mu_\theta(z)\|^2}{2\tau^2}
\right)
```

Here:

- $D$ is the number of observation dimensions.
- $\mu_\theta(z)$ is the decoder's predicted mean.
- $\tau^2$ is the variance of the observation distribution.

The encoder variance $\sigma_k^2$ represents uncertainty in the latent variable, whereas the decoder variance $\tau^2$ represents variability in observations conditioned on the latent variable.

Using the decoder mean as the representative reconstruction gives:

```math
\hat{x}
=
\mu_\theta(z)
```

Taking the negative logarithm of the Gaussian density yields:

```math
-\log p_\theta(x\mid z)
=
\frac{D}{2}\log(2\pi\tau^2)
+
\frac{1}{2\tau^2}
\|x-\hat{x}\|^2
```

When the observation variance is fixed, the first term is constant with respect to the trainable parameters:

```math
-\log p_\theta(x\mid z)
=
C
+
\frac{1}{2\tau^2}
\|x-\hat{x}\|^2
```

The squared error is:

```math
\|x-\hat{x}\|^2
=
\sum_{i=1}^{D}
(x_i-\hat{x}_i)^2
```

Mean Squared Error (MSE) divides this sum by the number of observation dimensions:

```math
\mathrm{MSE}(x,\hat{x})
=
\frac{1}{D}
\sum_{i=1}^{D}
(x_i-\hat{x}_i)^2
```

For fixed isotropic variance, minimizing Gaussian NLL is equivalent to minimizing squared error when considering the reconstruction term in isolation.

**Loss scaling matters when combining reconstruction and KL losses.** Although squared error and MSE have the same minimizers when optimized independently for fixed $D$, dividing by the observation dimensionality or omitting the Gaussian NLL coefficient changes the relative contribution of reconstruction loss to the complete VAE objective.

Furthermore, when the decoder variance is trainable, variance-dependent terms in the Gaussian NLL cannot be discarded arbitrarily.

#### Bernoulli Negative Log-Likelihood and Binary Cross-Entropy

For binary observations, such as images whose pixels are either zero or one, the decoder can define Bernoulli distributions.

A sigmoid function commonly converts each decoder output into the probability that the corresponding observation equals one.

For example, a predicted pixel probability of $0.8$ assigns probability $0.8$ to a pixel value of one and probability $0.2$ to a pixel value of zero.

Assuming conditional independence across observation dimensions, the likelihood is:

```math
p_\theta(x\mid z)
=
\prod_{i=1}^{D}
\hat{x}_i^{x_i}
(1-\hat{x}_i)^{1-x_i}
```

Taking the negative logarithm gives:

```math
-\log p_\theta(x\mid z)
=
-\sum_{i=1}^{D}
\left[
x_i\log\hat{x}_i
+
(1-x_i)\log(1-\hat{x}_i)
\right]
```

This is the summed Binary Cross-Entropy (BCE).

Here, $x_i$ is the observed binary value, and $\hat{x}_i$ is the predicted probability that the value equals one.

- When $x_i=1$, only the first logarithmic term contributes to the loss.
- When $x_i=0$, only the second logarithmic term contributes to the loss.

The loss increases when the decoder assigns a low probability to the actual observation.

#### Categorical Negative Log-Likelihood and Cross-Entropy

For observations belonging to exactly one of several mutually exclusive categories, the decoder can define a categorical distribution.

A softmax function commonly produces category probabilities whose sum equals one.

For example, consider an observation belonging to one of three categories: red, green, or blue. If the observed category is green, its one-hot representation is $[0,1,0]$. If the decoder predicts probabilities $[0.1,0.8,0.1]$, the likelihood of the observed category is $0.8$.

For $M$ possible categories, the likelihood is:

```math
p_\theta(x\mid z)
=
\prod_{i=1}^{M}
\hat{x}_i^{x_i}
```

The negative log-likelihood becomes:

```math
-\log p_\theta(x\mid z)
=
-\sum_{i=1}^{M}
x_i\log\hat{x}_i
```

This is Categorical Cross-Entropy (CE).

Since only the element corresponding to the observed category equals one in the one-hot vector, the loss reduces to the negative logarithm of the probability assigned to that category.

#### Comparing Reconstruction Objectives

| Observation type | Decoder distribution | Reconstruction loss |
|---|---|---|
| Continuous observations | Gaussian | A term proportional to squared error under fixed isotropic variance |
| Conditionally independent binary observations | Bernoulli | Binary Cross-Entropy |
| Mutually exclusive categories | Categorical | Categorical Cross-Entropy |

Although these losses have different computational forms, they share the same probabilistic objective: assigning high likelihood to observed data.

Choosing a reconstruction loss therefore amounts to choosing how the decoder models the conditional observation distribution.

### Joint Optimization of the Encoder and Decoder

For a VAE with a standard normal prior and a diagonal Gaussian approximate posterior, the KL loss can be computed exactly, while the reconstruction loss is estimated using reparameterized latent samples.

Combining these terms gives the practical training objective:

```math
\mathcal{L}_{\mathrm{VAE}}(x,\theta,\phi)
\approx
\frac{1}{2}
\sum_{k=1}^{K}
\left(
\sigma_k^2(x;\phi)
+
\mu_k^2(x;\phi)
-
1
-
\log\sigma_k^2(x;\phi)
\right)
-
\frac{1}{L}
\sum_{l=1}^{L}
\log p_\theta(x\mid z^{(l)})
```

The latent samples are constructed using:

```math
\epsilon^{(l)}
\sim
\mathcal{N}(0,I)
```

```math
z^{(l)}
=
\mu_\phi(x)
+
\sigma_\phi(x)\odot\epsilon^{(l)}
```

The first term is the analytically evaluated KL loss. The second term is the Monte Carlo estimate of reconstruction loss.

Because the reconstruction expectation is approximated using finitely many samples, the loss computed during an individual forward pass can differ from the exact negative ELBO.

#### Training Computation

A complete training iteration consists of the following operations:

1. **Encoding:** Compute the posterior mean and standard deviation from the input observation.
2. **KL loss:** Evaluate the closed-form divergence between the approximate posterior and the standard normal prior.
3. **Reparameterization:** Draw standard normal noise and transform it into a posterior latent sample.
4. **Decoding:** Construct the conditional observation distribution from the latent sample.
5. **Total loss:** Combine the reconstruction NLL with the KL loss.
6. **Backpropagation:** Compute gradients and update the encoder and decoder parameters.

The computational dependencies can be summarized as:

```text
Input
|
v
Encoder
|
+--------------------------+
|                          |
v                          v
Posterior parameters      KL loss
|
v
Reparameterized sample
|
v
Decoder
|
v
Observation distribution
|
v
Reconstruction loss
|                          |
+--------------------------+
|
v
Total loss
|
v
Backpropagation
```

#### Gradient Contributions

The KL loss depends directly on the approximate posterior constructed by the encoder. The reconstruction loss depends on both the decoder parameters and the latent representation produced by the encoder.

Even a capable decoder may struggle to reconstruct an observation if the latent variable does not preserve its important characteristics.

For a VAE with a fixed prior, the encoder gradient is:

```math
\nabla_\phi\mathcal{L}_{\mathrm{VAE}}
=
\nabla_\phi\mathcal{L}_{\mathrm{KL}}
+
\nabla_\phi\mathcal{L}_{\mathrm{recon}}
```

The decoder gradient is:

```math
\nabla_\theta\mathcal{L}_{\mathrm{VAE}}
=
\nabla_\theta\mathcal{L}_{\mathrm{recon}}
```

The encoder therefore receives gradient contributions from both loss terms, whereas the decoder receives gradients from the reconstruction term.

This division of responsibilities explains why the reparameterization trick is essential to joint optimization. It allows reconstruction gradients to guide the encoder toward informative latent representations while KL gradients regularize the corresponding distributions.

#### Dataset-Level Optimization

For a training dataset containing $N$ observations, the overall objective is to find encoder and decoder parameters that minimize the sum of the individual VAE losses:

```math
(\theta^*,\phi^*)
=
\arg\min_{\theta,\phi}
\sum_{i=1}^{N}
\mathcal{L}_{\mathrm{VAE}}
(x^{(i)},\theta,\phi)
```

Here, $x^{(i)}$ denotes the $i$-th training observation, and $\theta^*$ and $\phi^*$ are the decoder and encoder parameters that minimize the dataset-level objective.

In practice, training uses mini-batches rather than evaluating the entire dataset in every iteration. Losses and gradients are estimated using the observations in each mini-batch together with sampled latent variables. Optimization methods such as Stochastic Gradient Descent (SGD) then iteratively update the model parameters.

### Practical Considerations and Limitations

The standard VAE objective combines analytical calculations with stochastic estimation, but its implementation depends on several important assumptions and trade-offs.

- **Posterior covariance:** Diagonal Gaussian covariance reduces computational cost by assuming conditional independence between latent dimensions. It does not explicitly model posterior covariance between those dimensions.
- **Reconstruction estimation:** Increasing the number of latent samples generally reduces estimation variability but increases decoder computation.
- **Loss balance:** Excessive emphasis on reconstruction can weaken compatibility with the prior, while excessive emphasis on KL minimization can suppress input-specific information.
- **Loss scaling:** Replacing summed squared error with MSE or removing Gaussian NLL coefficients changes the relative weighting of reconstruction and KL losses.
- **Trainable observation variance:** Variance-dependent terms must be retained when the decoder learns its observation variance.
- **Stochastic gradients:** Noise is held fixed within a corresponding forward and backward pass, not throughout the entire training process.

The central mechanism of VAE training is the integration of probabilistic latent representations with differentiable neural network optimization. The ELBO combines reconstruction and latent regularization, Monte Carlo estimation approximates the expected reconstruction loss, and reparameterization enables gradients to propagate through stochastic latent sampling.

Together, these mechanisms allow the encoder and decoder to learn representations that preserve observation-specific information while supporting generation from the prior without requiring an original input.`

---

<a id="section-9"></a>
## 9. Vae Limitations Variants

### VAE Limitations and Architectural Variants

A standard Variational Autoencoder (VAE) learns a continuous latent space from which new data can be generated. However, preserving fine-grained features, retaining useful input information, and controlling individual factors of variation remain challenging.

Several VAE variants address these limitations by modifying different aspects of the model:

- **NVAE:** introduces hierarchical continuous latent variables.
- **VQ-VAE:** replaces continuous latent representations with discrete codes.
- **VQ-VAE-2:** combines vector quantization with hierarchical latent representations.
- **Beta-VAE:** modifies the training objective to encourage disentangled representations.

These approaches address different problems. Generating realistic images and learning informative, controllable latent representations are related but distinct objectives.

### Generation Quality and Diversity

#### Blurry Reconstructions and the Averaging Effect

A common limitation of standard VAEs is that reconstructed or generated images may exhibit blurry boundaries and textures. This can occur when the latent representation contains insufficient information or when the decoder's output distribution cannot adequately represent complex data.

Consider several facial images in which the eyes appear at slightly different positions. Computing their pixel-wise average produces blurred boundaries around the eyes, even when each original image is sharp.

A similar averaging effect can occur with a Gaussian decoder that uses fixed isotropic covariance. Its negative log-likelihood takes the following form:

```math
-\log p_\theta(x\mid z)
=
\frac{1}{2\sigma^2}
\sum_{i=1}^{N}
(x_i-\mu_{\theta,i}(z))^2+C
```

where:

- $x_i$ is the observed pixel value.
- $\mu_{\theta,i}(z)$ is the corresponding mean predicted by the decoder.
- $\sigma^2$ is the fixed variance of the output distribution.
- $N$ is the number of output dimensions.
- $C$ is a constant independent of the trainable parameters.

Under this distributional assumption, minimizing the negative log-likelihood is equivalent to minimizing a scaled squared reconstruction error.

When the latent variable cannot distinguish between several plausible outputs, the decoder tends to predict their conditional mean. Fine details appearing at different positions may therefore be averaged together, producing blurry reconstructions.

However, averaging is not the only explanation for blurry VAE outputs. Reconstruction quality also depends on:

- The amount of information retained in the latent representation.
- The assumptions imposed by the decoder's output distribution.
- The reconstruction objective.
- The representational capacity of the neural networks.

#### Quality–Diversity Trade-off

Generative models must be evaluated along two distinct dimensions:

- **Quality:** how realistic and detailed individual generated samples are.
- **Diversity:** how broadly generated samples cover the different structures and characteristics of the observed data.

A model that repeatedly generates similar but realistic faces has limited diversity. A model that generates many different faces with poorly defined details has limited sample quality.

Depending on the training method and sampling conditions, improving quality may reduce diversity. However, these properties are not inherently opposed. Improving the model's representational capacity can potentially improve both.

The quality–diversity trade-off is a general generative modeling problem and should not be confused with the specific mechanisms responsible for blurry VAE reconstructions.

### Posterior Collapse and Latent Information Loss

Posterior collapse occurs when the approximate posterior becomes nearly independent of the input and approaches the prior distribution. Consequently, the latent variable carries little information about the original observation.

Consider handwritten digits 3 and 8. To reconstruct them accurately, the encoder must preserve their structural differences. If both inputs produce identical latent distributions, samples drawn from those distributions cannot reliably distinguish the original digits.

#### Imbalance Between Reconstruction and Regularization

The reconstruction loss encourages the model to preserve input information:

```math
\mathcal{L}_{\mathrm{recon}}
=
-\mathbb{E}_{z\sim q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
```

The standard VAE minimizes the combined objective:

```math
\mathcal{L}_{\mathrm{VAE}}
=
\mathcal{L}_{\mathrm{recon}}
+
D_{\mathrm{KL}}\big(
q_\phi(z\mid x)\|p(z)
\big)
```

Here, $q_\phi(z\mid x)$ is the approximate posterior, $p(z)$ is the prior, and $p_\theta(x\mid z)$ is the decoder's conditional output distribution.

The reconstruction term encourages informative latent representations, while the KL divergence penalizes deviations from the prior.

If the KL term dominates the learning process, the encoder may approach the following state:

```math
q_\phi(z\mid x)\approx p(z),
\qquad \forall x
```

Consequently,

```math
D_{\mathrm{KL}}\big(
q_\phi(z\mid x)\|p(z)
\big)
\approx 0
```

Although this minimizes the regularization cost, it also weakens the ability of the latent variable to communicate input-specific information.

#### Mutual Information Perspective

Mutual information measures how much observing one variable reduces uncertainty about another.

If the approximate posterior is exactly equal to the prior for every input, then $x$ and $z$ become statistically independent under the joint distribution defined by the encoder. Their mutual information is therefore zero.

In this situation, observing the latent variable provides no information about which input produced it.

#### Main Causes of Posterior Collapse

Two important mechanisms can lead to posterior collapse:

- **Excessive regularization:** the KL penalty makes preserving input-specific information more costly than matching the prior.
- **An overly powerful decoder:** the decoder can model the data distribution sufficiently well without relying on the latent variable.

The visible consequences depend on decoder capacity. A simple decoder may produce averaged reconstructions when latent information is lost. A more expressive decoder may continue generating realistic samples while largely ignoring the latent representation.

Therefore, neither a small KL divergence nor sharp generated images alone establishes that the model has learned useful latent features.

### NVAE: Hierarchical Continuous Latent Variables

NVAE (Nouveau VAE), introduced in 2020, is a hierarchical VAE that combines deep neural networks with multiple groups of continuous stochastic latent variables.

Its central design principle is to represent complex data at several levels of abstraction rather than relying on a single latent vector.

A building image, for example, contains information at different scales:

- Overall height, shape, and spatial structure.
- The arrangement of windows and entrances.
- Fine details such as brick textures.

Although a single latent vector can represent these characteristics, learning both global structure and local details can be difficult for complex, high-resolution images.

#### Hierarchical Probability Structure

Hierarchical latent variable models divide the representation into multiple groups and model probabilistic dependencies between them.

A general hierarchical generative distribution can be expressed as:

```math
p_\theta(z_1,\ldots,z_L)
=
p(z_1)
\prod_{l=2}^{L}
p_\theta(z_l\mid z_1,\ldots,z_{l-1})
```

where:

- $L$ is the number of latent variable groups.
- $z_l$ denotes the $l$-th latent group.
- $p(z_1)$ is the prior distribution of the first group.
- Each subsequent group is generated conditionally on previously generated groups.

Instead of sampling every latent group independently, the model uses previously generated information to construct subsequent conditional distributions.

The conceptual generation process is:

```text
Sample higher-level latent variables
|
v
Sample conditional latent variables
|
v
Combine features across multiple levels
|
v
Decoder
|
v
Generated image
```

#### Representation Across Multiple Scales

The roles of hierarchical latent groups can be understood intuitively as follows:

| Latent level | Illustrative representation |
|---|---|
| Higher level | Global shape and spatial composition |
| Intermediate level | Major components and their relative arrangement |
| Lower level | Boundaries, colors, and fine textures |

These semantic roles are not guaranteed to emerge exactly as described. The architectural advantage is that the model can represent features at different spatial resolutions and abstraction levels.

NVAE uses this capacity to model both the overall structure of an image and fine-grained characteristics, such as facial features, skin textures, and hair.

The main trade-off is computational and architectural complexity. Increasing network depth and the number of latent groups increases the resources required for training and generation.

### VQ-VAE: Discrete Latent Representations

VQ-VAE (Vector Quantized Variational Autoencoder) learns discrete latent representations by mapping continuous encoder outputs to a finite collection of learned representative vectors.

Images frequently contain recurring patterns, including edges, curves, colors, and textures. Rather than representing every occurrence with a different continuous vector, VQ-VAE allows similar features to share reusable codes.

#### Codebook and Vector Quantization

A **codebook** is a collection of trainable representative vectors. **Vector quantization** maps a continuous vector to one of these representatives.

Suppose a codebook contains three vectors:

```math
e_1=(0,0),\qquad
e_2=(1,1),\qquad
e_3=(2,2)
```

If the encoder produces $(0.9,1.1)$, the nearest representative is $(1,1)$. Another encoder output, such as $(1.1,0.9)$, may select the same representative.

Different continuous vectors can therefore be represented by the same discrete code.

The nearest codebook entry is selected by minimizing the squared Euclidean distance:

```math
k^*
=
\arg\min_{k\in\{1,\ldots,K\}}
\|z_e(x)-e_k\|_2^2
```

The quantized latent representation is then:

```math
z_q(x)=e_{k^*}
```

where:

- $K$ is the number of codebook entries.
- $e_k$ is the $k$-th representative vector.
- $z_e(x)$ is the continuous encoder output.
- $k^*$ is the index of the nearest codebook entry.
- $z_q(x)$ is the quantized latent representation.

Although the codebook vectors themselves contain real-valued components, the selected index is restricted to one of $K$ discrete values.

By assigning discrete codes to multiple spatial locations, the model can represent an entire image as a combination of learned codes.

```text
Input data
|
v
Encoder
|
v
Continuous latent representation
|
v
Nearest codebook entry selection
|
v
Quantized latent representation
|
v
Decoder
|
v
Reconstructed data
```

#### Training with the Straight-Through Estimator

Vector quantization introduces a differentiation problem.

Small changes in the encoder output do not change the quantized representation as long as the same codebook entry remains the nearest vector. When the output crosses a selection boundary, the quantized representation changes discontinuously.

Consequently, ordinary differentiation through the nearest-neighbor selection operation does not provide useful gradients to the encoder. The reparameterization trick used for continuous Gaussian sampling cannot be applied directly to this discrete selection process.

VQ-VAE addresses this problem using the **straight-through estimator**:

- During the forward pass, the model selects the actual nearest codebook vector.
- During the backward pass, the quantization operation is treated approximately as an identity function.
- Gradients from the decoder are passed back to the encoder through this approximation.

The straight-through estimator is not the exact derivative of the quantization operation. It is a gradient approximation that enables training despite the discrete selection step.

Additional training losses encourage the encoder outputs and codebook vectors to remain appropriately aligned.

#### Generation with Discrete Codes

Independently sampling arbitrary codebook entries is generally insufficient for generating coherent images.

For example, if an image contains an object boundary at one spatial location, nearby locations are likely to contain features that continue that boundary.

VQ-VAE can separately model the probability distribution of learned discrete codes. New code combinations can then be sampled from this distribution and passed to the decoder to generate data with structures resembling those found in the training data.

### VQ-VAE-2: Hierarchical Discrete Representations

VQ-VAE-2 combines vector quantization with a hierarchical latent architecture.

Instead of constructing latent codes at a single spatial resolution, it uses multiple resolutions to represent global structure and local details.

The hierarchy consists of:

- **Top-level latent codes:** relatively low-resolution representations of global shape and broad spatial features.
- **Bottom-level latent codes:** relatively high-resolution representations that supplement the top-level information with local features and fine details.

For a bird image, the top-level codes might represent its overall posture and body shape, while the bottom-level codes might capture feather colors and textures.

As with continuous hierarchical models, these semantic roles are illustrative rather than guaranteed.

The generation process follows a conditional hierarchy:

```text
Sample top-level latent codes
|
v
Sample bottom-level codes
conditioned on top-level codes
|
v
Combine both levels of representation
|
v
Decoder
|
v
Generated image
```

#### NVAE vs. VQ-VAE-2

Both architectures represent information hierarchically, but they differ in the type of latent variables they use.

| Property | NVAE | VQ-VAE-2 |
|---|---|---|
| Latent representation | Continuous | Discrete |
| Hierarchical units | Stochastic latent variable groups | Quantized latent codes |
| Representation mechanism | Conditional latent distributions | Codebook-based vector quantization |
| Main objective | Improve multilevel representation capacity | Combine global structure with fine-grained discrete features |

Hierarchical discrete representations can effectively model complex image structures and detailed textures. However, the model must learn both the quantized representations and the probability distributions over codes at multiple levels.

This increases the complexity of the training and generation pipelines.

### Beta-VAE: Disentangled Latent Representations

Beta-VAE modifies the standard VAE objective to encourage latent representations in which different factors of variation are separated.

Unlike NVAE and VQ-VAE, its primary modification is not the latent architecture or representation type. Instead, it changes the strength of the regularization imposed during training.

#### Factors of Variation and Disentanglement

Consider a facial image whose appearance depends on orientation, expression, and lighting.

In an entangled representation, modifying one latent dimension to change facial orientation may also alter expression and lighting. Information about several factors of variation is distributed across overlapping latent dimensions.

A **disentangled representation** aims to associate different factors of variation with separate latent dimensions or groups of variables.

Such a representation can make selective control easier. For example, facial orientation may be changed while preserving other visual characteristics.

#### Weighted KL Divergence

The standard VAE objective assigns a weight of one to the KL divergence:

```math
\mathcal{L}_{\mathrm{VAE}}
=
\mathcal{L}_{\mathrm{recon}}
+
D_{\mathrm{KL}}\big(
q_\phi(z\mid x)\|p(z)
\big)
```

Beta-VAE introduces a hyperparameter $\beta$ that controls the strength of latent regularization:

```math
\mathcal{L}_{\beta\text{-VAE}}
=
\mathcal{L}_{\mathrm{recon}}
+
\beta D_{\mathrm{KL}}\big(
q_\phi(z\mid x)\|p(z)
\big),
\qquad \beta\geq 1
```

Increasing $\beta$ makes deviations from the prior more costly without necessarily requiring changes to the encoder or decoder architecture.

For example, suppose:

```math
\mathcal{L}_{\mathrm{recon}}=10,
\qquad
D_{\mathrm{KL}}=2
```

The standard VAE objective is:

```math
\mathcal{L}_{\mathrm{VAE}}=10+2=12
```

With $\beta=4$, the weighted objective becomes:

```math
\mathcal{L}_{\beta\text{-VAE}}
=
10+4\times 2=18
```

The reconstruction loss remains unchanged in this example, but the cost of deviating from the prior increases.

#### Latent Information Bottleneck

Beta-VAE typically uses a prior consisting of independent standard normal latent dimensions.

Encouraging the approximate posterior to approach this prior can reduce statistical dependencies between latent dimensions and restrict the amount of information transmitted from the input to the latent representation.

This creates a **latent information bottleneck**. Because the model cannot freely preserve all input information, it must selectively retain features that are important for reconstruction.

Under suitable architectural and data conditions, this constraint can encourage the separation of different factors of variation.

#### Regularization–Reconstruction Trade-off

The choice of $\beta$ determines the balance between reconstruction and regularization.

| Regularization weight | Effect |
|---|---|
| $\beta=1$ | Recovers the standard VAE objective |
| $\beta>1$ | Strengthens regularization and may encourage disentanglement |
| Excessively large $\beta$ | May remove essential information, degrade reconstruction, or increase the risk of posterior collapse |

Statistical independence and semantic disentanglement are not equivalent. Even if latent dimensions exhibit weak statistical dependencies, individual dimensions are not guaranteed to correspond to interpretable factors such as facial orientation or expression.

Beta-VAE encourages disentanglement but does not guarantee it. It is also not a direct solution to posterior collapse. Excessively strong regularization can instead increase latent information loss.

### Comparison of Major VAE Variants

The principal differences between these models concern how latent information is structured, represented, and constrained during training.

| Model | Latent representation | Core design | Primary purpose |
|---|---|---|---|
| Standard VAE | Continuous | Reconstruction loss and KL regularization | Probabilistic representation learning and generation |
| NVAE | Hierarchical continuous | Multiple groups of stochastic latent variables | Improve the representation of complex data |
| VQ-VAE | Discrete | Codebook and vector quantization | Learn reusable discrete codes |
| VQ-VAE-2 | Hierarchical discrete | Latent codes at different spatial resolutions | Represent global structure and fine details |
| Beta-VAE | Typically continuous | Weighted KL divergence | Encourage disentanglement and representation control |

Each variant modifies a different aspect of the standard VAE:

- **NVAE** expands the hierarchical structure of continuous latent representations.
- **VQ-VAE** changes the representation from continuous values to discrete codes.
- **VQ-VAE-2** combines discrete representations with a multilevel hierarchy.
- **Beta-VAE** changes the training objective to regulate the information retained in the latent representation.

The development of VAE variants is not simply a progression toward sharper generated images. It reflects different approaches to organizing, preserving, and controlling information in latent spaces.

No single architecture automatically improves generation quality, diversity, information preservation, and interpretability simultaneously. Model architecture and training constraints must therefore be selected according to the characteristics of the data and the intended use of the latent representation.`

---

## 🎯 Key Insight

The defining feature of a VAE is not simply its ability to reconstruct inputs through stochastic latent codes. It is the integration of representation learning, approximate Bayesian inference, and probabilistic generation within a unified optimization framework.

Variational inference makes posterior approximation tractable, the ELBO balances reconstruction with prior regularization, and reparameterization enables gradient-based learning through stochastic sampling. Together, these components allow a VAE to preserve useful information about observed data while learning a latent space from which new data can be generated.`

---

## 📚 Related Advanced Topics

- [Encoder Decoder Autoencoder](https://zeromathai.com/en/encoder-decoder-autoencoder-course-en/)
- [Variational Inference Approximate Posterior](https://zeromathai.com/en/variational-inference-approximate-posterior-course-en/)
- [Elbo Variational Optimization](https://zeromathai.com/en/elbo-variational-optimization-course-en/)
- [Generative Latent Variable Models](https://zeromathai.com/en/generative-latent-variable-models-course-en/)
- [Vae Probabilistic Generation](https://zeromathai.com/en/vae-probabilistic-generation-course-en/)
- [Output Distribution Decoder Design](https://zeromathai.com/en/output-distribution-decoder-design-course-en/)
- [Vae Architecture Training Generation](https://zeromathai.com/en/vae-architecture-training-generation-course-en/)
- [Vae Objective Reparameterization](https://zeromathai.com/en/vae-objective-reparameterization-course-en/)
- [Vae Limitations Variants](https://zeromathai.com/en/vae-limitations-variants-course-en/)

---

## ⭐ Note

This GitHub version is adapted from the full ZeroMathAI lecture for repository-friendly reading.

---

## 🔗 Navigation

This is the only lecture in the current set.
