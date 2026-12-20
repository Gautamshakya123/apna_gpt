# Cloud Computing Notes

Sample study notes written for the NotesGPT project by Gautam Shakya.
Replace or extend this file with your own notes. More notes give a better model.

## Unit 1: Introduction to Cloud Computing

Cloud computing is a model for delivering computing resources such as servers, storage, databases, networking and software over the internet on demand. The user pays only for what they use, and the provider manages the underlying hardware.

The NIST definition describes five essential characteristics of cloud computing:

1. On-demand self-service: a user can provision computing capability, such as server time or storage, automatically without human interaction with the provider.
2. Broad network access: capabilities are available over the network and accessed through standard devices such as laptops, phones and tablets.
3. Resource pooling: the provider's resources are pooled to serve many consumers using a multi-tenant model, with physical and virtual resources assigned dynamically according to demand.
4. Rapid elasticity: capabilities can be scaled out and scaled in quickly, sometimes automatically, so resources appear unlimited to the user.
5. Measured service: resource usage is monitored, controlled and reported, which gives transparency to both the provider and the consumer.

### Evolution of cloud computing

Cloud computing grew out of earlier ideas. Mainframe time-sharing let many users share one large computer. Cluster computing joined many computers in one location to work as a single system. Grid computing connected geographically distributed resources to solve large problems. Utility computing introduced the idea of paying for computing like electricity. Virtualization made it possible to run many isolated machines on one physical server. Web services and service-oriented architecture made software available over the network. Cloud computing combines all of these ideas.

### Advantages of cloud computing

- Lower capital expenditure, because there is no need to buy servers up front.
- Scalability and elasticity, because resources grow and shrink with demand.
- High availability, because providers run many data centres with redundancy.
- Faster deployment, because a new server can be started in minutes.
- Access from anywhere with an internet connection.

### Disadvantages of cloud computing

- Dependence on internet connectivity.
- Security and privacy concerns, since data is stored with a third party.
- Vendor lock-in, which makes it hard to move between providers.
- Limited control over the underlying infrastructure.
- Costs can grow quickly if usage is not monitored.

## Unit 2: Cloud Enabling Technologies

### Service-Oriented Architecture (SOA)

Service-oriented architecture is a design style in which an application is built from loosely coupled services. Each service performs one business function and communicates through a well-defined interface. Services can be reused, combined and replaced independently. SOA is one of the foundations of cloud computing because cloud services are exposed as services over the network.

### Web services, SOAP and REST

A web service is software that makes a function available over the network using standard protocols. SOAP is a protocol that uses XML messages and a strict contract described by WSDL. REST, or Representational State Transfer, is an architectural style that uses standard HTTP methods such as GET, POST, PUT and DELETE to act on resources identified by URLs. REST is stateless, lightweight and usually exchanges JSON, which is why most cloud APIs are RESTful.

### Publish-subscribe model

In the publish-subscribe model, senders called publishers send messages to a topic without knowing who will receive them. Receivers called subscribers register interest in a topic and receive matching messages. This decouples the parts of a system and is used in cloud messaging services.

### Virtualization

Virtualization is the creation of a virtual version of a resource such as a server, storage device, network or operating system. A hypervisor, also called a virtual machine monitor, is the software layer that creates and runs virtual machines.

There are two types of hypervisor:

- Type 1, or bare-metal, hypervisors run directly on the hardware. Examples are VMware ESXi, Microsoft Hyper-V and Xen.
- Type 2, or hosted, hypervisors run on top of a host operating system. Examples are VirtualBox and VMware Workstation.

Types of virtualization:

- Full virtualization: the guest operating system runs unmodified and is unaware that it is virtualized. The hypervisor uses binary translation or hardware support to handle privileged instructions.
- Paravirtualization: the guest operating system is modified to communicate with the hypervisor through hypercalls, which reduces overhead.
- Hardware-assisted virtualization: the processor provides special support, such as Intel VT-x and AMD-V, so that virtualization is faster.
- Operating-system-level virtualization: many isolated user spaces, called containers, share one operating system kernel. Docker is the best-known example.

Virtualization can also be applied to storage, networks, desktops and applications.

### Virtual machines versus containers

A virtual machine includes a full guest operating system, so it is heavier and slower to start but strongly isolated. A container shares the host kernel and includes only the application and its libraries, so it is lightweight and starts in seconds. Kubernetes is a system for orchestrating containers across many machines.

## Unit 3: Cloud Architecture, Services and Storage

### Cloud service models

- Infrastructure as a Service (IaaS): the provider offers virtual machines, storage and networks. The user manages the operating system and applications. Examples are Amazon EC2, Google Compute Engine and Azure Virtual Machines.
- Platform as a Service (PaaS): the provider offers a platform for building and running applications without managing servers. The user manages only the application and data. Examples are Google App Engine, Heroku and Azure App Service.
- Software as a Service (SaaS): the provider delivers complete software over the internet. The user simply uses the application. Examples are Gmail, Google Docs, Salesforce and Microsoft 365.

A simple way to remember the difference: in IaaS you rent the computer, in PaaS you rent the platform, and in SaaS you rent the finished software.

### Cloud deployment models

- Public cloud: owned by a provider and shared by many organisations over the internet. It is low cost and highly scalable.
- Private cloud: used by a single organisation, either on its own premises or hosted by a provider. It offers more control and security.
- Hybrid cloud: a combination of public and private clouds that allows data and applications to move between them.
- Community cloud: shared by several organisations with common concerns, such as government departments or hospitals.

### Layered cloud architecture

Cloud architecture is often described in layers. The infrastructure layer contains physical servers, storage and networks. The virtualization layer turns these into pooled virtual resources. The platform layer provides runtime environments and middleware. The application layer delivers software to users. A management layer handles monitoring, billing, security and provisioning across all layers.

### Cloud storage

Cloud storage keeps data on remote servers managed by a provider.

- Object storage stores data as objects with metadata and a unique key. It is highly scalable and used for files, backups and media. Amazon S3 is an example.
- Block storage provides raw volumes that attach to virtual machines like hard disks. Amazon EBS is an example.
- File storage provides a shared file system accessed over a network. Amazon EFS is an example.

Storage as a Service lets users rent storage capacity instead of buying disks.

## Unit 4: Resource Management and Security in Cloud

### Resource provisioning

Resource provisioning means allocating computing resources to users and applications. Static provisioning allocates resources in advance based on expected demand. Dynamic provisioning allocates resources at run time according to actual demand. Auto-scaling automatically adds or removes instances based on metrics such as CPU usage.

### Load balancing

A load balancer distributes incoming requests across several servers so that no single server is overloaded. Common algorithms are round robin, least connections and weighted distribution. Load balancing improves availability and response time.

### Service Level Agreement (SLA)

A service level agreement is a contract between the cloud provider and the customer. It defines the expected level of service, such as uptime percentage, response time, support and the penalties if the provider fails to meet these targets.

### Cloud security challenges

- Data breaches and data loss.
- Insecure interfaces and APIs.
- Account hijacking and weak identity management.
- Malicious insiders.
- Multi-tenancy risks, where one tenant could affect another.
- Compliance with legal and regulatory requirements.

### Security measures

- Identity and Access Management (IAM) controls who can access which resources.
- Encryption protects data at rest and in transit.
- Firewalls and security groups filter network traffic.
- Multi-factor authentication adds a second check when signing in.
- Monitoring and logging help detect suspicious activity.

Cloud security follows a shared responsibility model. The provider is responsible for the security of the cloud, such as physical data centres and hardware. The customer is responsible for security in the cloud, such as their data, user accounts and configuration.

## Unit 5: Cloud Technologies and Advancements

### Hadoop

Apache Hadoop is an open-source framework for storing and processing very large data sets across clusters of commodity computers. Its main parts are HDFS, the Hadoop Distributed File System, which stores data in blocks replicated across nodes, and YARN, which manages cluster resources and schedules jobs.

### MapReduce

MapReduce is a programming model for processing large data in parallel. In the map phase, input data is split and each piece is turned into key-value pairs. In the shuffle and sort phase, all values with the same key are grouped together. In the reduce phase, the grouped values are combined to produce the final result. A classic example is counting how many times each word appears in a large collection of documents.

### OpenStack

OpenStack is an open-source platform for building private and public clouds. Its main components include Nova for compute, Swift for object storage, Cinder for block storage, Neutron for networking, Keystone for identity and Glance for virtual machine images.

### Google App Engine

Google App Engine is a Platform as a Service that lets developers deploy web applications without managing servers. It scales applications automatically according to traffic.

### Federated cloud and inter-cloud

A federated cloud connects the cloud services of several providers so that they can share resources and handle peaks in demand together. Inter-cloud is the broader idea of a cloud of clouds, where services move across providers according to need.

### Emerging trends

- Serverless computing, where code runs as functions triggered by events and the user never manages servers. AWS Lambda is an example.
- Edge computing, where data is processed close to where it is produced to reduce latency.
- Multi-cloud strategies, where an organisation uses more than one provider to avoid lock-in.
