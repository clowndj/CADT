"""Strategy for CADT_FEDFTG"""

import copy
import io
import math
import time
from collections import defaultdict
from logging import INFO
from typing import Callable, Iterable, Optional

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Message,
    MessageType,
    MetricRecord,
    RecordDict,
)
from flwr.server import Grid
from flwr.common import log
from flwr.serverapp.exception import InconsistentMessageReplies
from flwr.serverapp.strategy import FedAvg, Result
from flwr.serverapp.strategy.strategy_utils import (
    log_strategy_start_info,
    sample_nodes,
)

# Local modules
from utils.agg_method import agg_cadt_fedftg
from utils.model.models import gen
from utils.utils import sample_clients, cosine_lr_decay


# pylint: disable=too-many-return-statements
def validate_message_reply_consistency(
    replies: list[RecordDict], weighted_by_key: str, check_arrayrecord: bool
) -> None:
    """Validate that replies contain exactly one ArrayRecord and one MetricRecord, and
    that the MetricRecord includes a weight factor key.

    These checks ensure that Message-based strategies behave consistently with
    *Ins/*Res-based strategies.
    """
    # Checking for ArrayRecord consistency
    # if check_arrayrecord:
    #     if any(len(msg.array_records) != 1 for msg in replies):
    #         raise InconsistentMessageReplies(
    #             reason="Expected exactly one ArrayRecord in replies. "
    #             "Skipping aggregation."
    #         )

    # Ensure all key are present in all ArrayRecords
    # record_key = next(iter(replies[0].array_records.keys()))
    # all_keys = set(replies[0][record_key].keys())
    # if any(set(msg.get(record_key, {}).keys()) != all_keys for msg in replies[1:]):
    #     raise InconsistentMessageReplies(
    #         reason="All ArrayRecords must have the same keys for aggregation. "
    #         "This condition wasn't met. Skipping aggregation."
    #     )

    # Checking for MetricRecord consistency
    if any(len(msg.metric_records) != 1 for msg in replies):
        raise InconsistentMessageReplies(
            reason="Expected exactly one MetricRecord in replies, but found more. "
            "Skipping aggregation."
        )

    # Ensure all key are present in all MetricRecords
    record_key = next(iter(replies[0].metric_records.keys()))
    all_keys = set(replies[0][record_key].keys())
    if any(set(msg.get(record_key, {}).keys()) != all_keys for msg in replies[1:]):
        raise InconsistentMessageReplies(
            reason="All MetricRecords must have the same keys for aggregation. "
            "This condition wasn't met. Skipping aggregation."
        )

    # Verify the weight factor key presence in all MetricRecords
    if weighted_by_key not in all_keys:
        raise InconsistentMessageReplies(
            reason=f"Missing required key `{weighted_by_key}` in the MetricRecord of "
            "reply messages. Cannot average ArrayRecords and MetricRecords. Skipping "
            "aggregation."
        )

    # Check that it is not a list
    if any(isinstance(msg[record_key][weighted_by_key], list) for msg in replies):
        raise InconsistentMessageReplies(
            reason=f"Key `{weighted_by_key}` in the MetricRecord of reply messages "
            "must be a single value (int or float), but a list was found. Skipping "
            "aggregation."
        )


# pylint: disable=too-many-instance-attributes
class CustomStrategy(FedAvg):

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        num_clients,
        fraction_clients,
        devcie,

        distill_config: dict,
        model_name: str,
        num_classes: int,

        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.total_rounds = 0
        self.num_clients = num_clients
        self.fraction_clients = fraction_clients
        # device
        self.device = devcie
        # cluster
        self.prev_global_model = None
        self.client_to_cluster = {cid: 0 for cid in range(self.num_clients)}
        self.client_state = defaultdict(
            lambda: {
                "fc_vec": {},
                "update": True,
            }
        )
        self.cluster_state = {}
        # distill
        self.distill_config = distill_config
        self.model_name = model_name
        self.num_classes = num_classes
        self.latent_dim = 100 if self.num_classes == 10 else 256
        self.generator = gen.CGeneratorA(
            nz=self.latent_dim, ngf=64, nc=3, img_size=32, n_cls=self.num_classes
        )
        self.generator = self.generator.to(self.device)


    def summary(self) -> None:
        """Log summary configuration of the strategy."""
        log(INFO, "\t├──> Sampling:")
        log(
            INFO,
            "\t│\t├──Fraction: train (%.2f) | evaluate ( %.2f)",
            self.fraction_train,
            self.fraction_evaluate,
        )
        log(
            INFO,
            "\t│\t├──Fraction clients: train (%.2f) | evaluate ( %.2f)",
            self.fraction_clients,
            self.fraction_clients,
        )  # pylint: disable=line-too-long
        log(
            INFO,
            "\t│\t├──Minimum nodes: train (%d) | evaluate (%d)",
            self.min_train_nodes,
            self.min_evaluate_nodes,
        )  # pylint: disable=line-too-long
        log(INFO, "\t│\t└──Minimum available nodes: %d", self.min_available_nodes)
        log(INFO, "\t└──> Keys in records:")
        log(INFO, "\t\t├── Weighted by: '%s'", self.weighted_by_key)
        log(INFO, "\t\t├── ArrayRecord key: '%s'", self.arrayrecord_key)
        log(INFO, "\t\t└── ConfigRecord key: '%s'", self.configrecord_key)

    def _group_construct_messages(
        self, record_dict: dict[int, RecordDict], message_type: str
    ) -> Iterable[Message]:
        """Construct messages carrying RecordDict payloads for each node."""
        messages = []
        for node_id, record in record_dict.items():
            message = Message(
                content=record,
                message_type=message_type,
                dst_node_id=node_id,
            )
            messages.append(message)
        return messages

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
        selected_clients=None,
    ) -> Iterable[Message]:
        """Configure the next round of federated training."""
        # Do not configure federated train if fraction_train is 0.
        if self.fraction_train == 0.0:
            return []
        
        # Sample nodes
        num_nodes = int(len(list(grid.get_node_ids())) * self.fraction_train)
        sample_size = max(num_nodes, self.min_train_nodes)
        node_ids, num_total = sample_nodes(grid, self.min_available_nodes, sample_size)
        log(
            INFO,
            "configure_train: Sampled %s nodes (out of %s)",
            len(node_ids),
            len(num_total),
        )
        # Sample clients
        clients_list = sample_clients(
            num_clients=self.num_clients,
            num_nodes=len(node_ids),
            selected_clients=selected_clients,
        )

        # Always inject current server round
        config["server-round"] = server_round

        config["lr"] = cosine_lr_decay(
            t=server_round,
            T=self.total_rounds,
            lr_max=config["lr_max"],
            lr_min=config["lr_min"],
        )
        self.distill_config["lr"] = config["lr"]
        self.distill_config["gen_lr"] = config["lr"]

        # Construct messages
        record_dict: dict[int, RecordDict] = {}
        for cid, node_id in zip(clients_list, node_ids):

            cfg = copy.deepcopy(config)
            cfg["cid"] = cid

            is_cluster = self.client_state[cid]["update"]
            cfg["cluster"] = is_cluster

            record = RecordDict(
                {
                    self.arrayrecord_key: arrays,
                    self.configrecord_key: cfg,
                }
            )

            if is_cluster:
                record["cluster_arrays"] = self.prev_global_model

            record_dict[node_id] = record

        return self._group_construct_messages(record_dict, MessageType.TRAIN)

    def _check_and_log_replies(
        self, replies: Iterable[Message], is_train: bool, validate: bool = True
    ) -> tuple[list[Message], list[Message]]:
        """Check replies for errors and log them.

        Parameters
        ----------
        replies : Iterable[Message]
            Iterable of reply Messages.
        is_train : bool
            Set to True if the replies are from a training round; False otherwise.
            This impacts logging and validation behavior.
        validate : bool (default: True)
            Whether to validate the reply contents for consistency.

        Returns
        -------
        tuple[list[Message], list[Message]]
            A tuple containing two lists:
            - Messages with valid contents.
            - Messages with errors.
        """
        if not replies:
            return [], []

        # Filter messages that carry content
        valid_replies: list[Message] = []
        error_replies: list[Message] = []
        for msg in replies:
            if msg.has_error():
                error_replies.append(msg)
            else:
                valid_replies.append(msg)

        log(
            INFO,
            "%s: Received %s results and %s failures",
            "aggregate_train" if is_train else "aggregate_evaluate",
            len(valid_replies),
            len(error_replies),
        )

        # Log errors
        for msg in error_replies:
            log(
                INFO,
                "\t> Received error in reply from node %d: %s",
                msg.metadata.src_node_id,
                msg.error.reason,
            )

        # Ensure expected ArrayRecords and MetricRecords are received
        if validate and valid_replies:
            validate_message_reply_consistency(
                replies=[msg.content for msg in valid_replies],
                weighted_by_key=self.weighted_by_key,
                check_arrayrecord=is_train,
            )

        return valid_replies, error_replies

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate ArrayRecords and MetricRecords in the received Messages."""
        valid_replies, _ = self._check_and_log_replies(replies, is_train=True)

        arrays, metrics = None, None
        if valid_replies:
            reply_contents = [msg.content for msg in valid_replies]

            enable_cluster = (server_round == (self.distill_config["warmup-rounds"] + 1))

            enable_distill = self.distill_config["use-distill"] and (
                server_round > self.distill_config["warmup-rounds"]
            )

            # Aggregate ArrayRecords
            arrays, self.client_to_cluster, self.generator = agg_cadt_fedftg(
                records=reply_contents,
                array_name=self.arrayrecord_key,
                weighted_name=self.weighted_by_key,
                use_cluster=enable_cluster,
                prev_global_model=self.prev_global_model,
                client_to_cluster=self.client_to_cluster,
                client_state=self.client_state,
                cluster_state=self.cluster_state,
                beta=self.distill_config["beta"],
                enable_distill=enable_distill,
                generator=self.generator,
                model_name=self.model_name,
                num_classes=self.num_classes,
                latent_dim=self.latent_dim,
                lr_gen=self.distill_config["gen_lr"],
                lr_model=self.distill_config["lr"],
                device=self.device,
            )

            # Aggregate MetricRecords
            metrics = self.train_metrics_aggr_fn(
                reply_contents,
                self.weighted_by_key,
            )

        return arrays, metrics

    def start(
        self,
        grid: Grid,
        initial_arrays: ArrayRecord,
        num_rounds: int = 3,
        timeout: float = 3600,
        train_config: Optional[ConfigRecord] = None,
        evaluate_config: Optional[ConfigRecord] = None,
        evaluate_fn: Optional[
            Callable[[int, ArrayRecord], Optional[MetricRecord]]
        ] = None,
    ) -> Result:
        """Execute the federated learning strategy.

        Runs the complete federated learning workflow for the specified number of
        rounds, including training, evaluation, and optional centralized evaluation.

        Parameters
        ----------
        grid : Grid
            The Grid instance used to send/receive Messages from nodes executing a
            ClientApp.
        initial_arrays : ArrayRecord
            Initial model parameters (arrays) to be used for federated learning.
        num_rounds : int (default: 3)
            Number of federated learning rounds to execute.
        timeout : float (default: 3600)
            Timeout in seconds for waiting for node responses.
        train_config : ConfigRecord, optional
            Configuration to be sent to nodes during training rounds.
            If unset, an empty ConfigRecord will be used.
        evaluate_config : ConfigRecord, optional
            Configuration to be sent to nodes during evaluation rounds.
            If unset, an empty ConfigRecord will be used.
        evaluate_fn : Callable[[int, ArrayRecord], Optional[MetricRecord]], optional
            Optional function for centralized evaluation of the global model. Takes
            server round number and array record, returns a MetricRecord or None. If
            provided, will be called before the first round and after each round.
            Defaults to None.

        Returns
        -------
        Results
            Results containing final model arrays and also training metrics, evaluation
            metrics and global evaluation metrics (if provided) from all rounds.
        """
        log(INFO, "Starting %s strategy:", self.__class__.__name__)
        log_strategy_start_info(
            num_rounds, initial_arrays, train_config, evaluate_config
        )
        self.summary()
        log(INFO, "")

        # Initialize if None
        train_config = ConfigRecord() if train_config is None else train_config
        evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config
        result = Result()

        t_start = time.time()
        # Evaluate starting global parameters
        if evaluate_fn:
            res = evaluate_fn(0, initial_arrays)
            log(INFO, "Initial global evaluation results: %s", res)
            if res is not None:
                result.evaluate_metrics_serverapp[0] = res

        self.total_rounds = num_rounds
        self.prev_global_model = copy.deepcopy(initial_arrays)
        arrays = initial_arrays

        round_num_clients = int(self.num_clients * self.fraction_clients)
        for current_round in range(1, num_rounds + 1):
            log(INFO, "")
            log(INFO, "[ROUND %s/%s]", current_round, num_rounds)

            # -----------------------------------------------------------------
            # --- TRAINING (CLIENTAPP-SIDE) -----------------------------------
            # -----------------------------------------------------------------

            # Call strategy to configure training round
            # Send messages and wait for replies
            round_train_num_nodes = int(
                int(len(list(grid.get_node_ids()))) * self.fraction_train
            )
            if round_num_clients > round_train_num_nodes:
                print(
                    f"[Round {current_round}] Using {round_train_num_nodes} nodes for {round_num_clients} clients\n"
                )

                num_batches = math.ceil(round_num_clients / round_train_num_nodes)
                all_train_replies = []
                selected_clients = []

                for batch_idx in range(num_batches):
                    print(f"[Round {current_round}] Batch {batch_idx+1}/{num_batches}")
                    batch_replies = grid.send_and_receive(
                        messages=self.configure_train(
                            current_round,
                            arrays,
                            train_config,
                            grid,
                            selected_clients,
                        ),
                        timeout=timeout,
                    )
                    all_train_replies.extend(batch_replies)
                train_replies = all_train_replies
            else:
                train_replies = grid.send_and_receive(
                    messages=self.configure_train(
                        current_round,
                        arrays,
                        train_config,
                        grid,
                    ),
                    timeout=timeout,
                )

            # Aggregate train
            agg_arrays, agg_train_metrics = self.aggregate_train(
                current_round,
                train_replies,
            )

            # Log training metrics and append to history
            if agg_arrays is not None:
                result.arrays = agg_arrays
                arrays = agg_arrays

            if agg_train_metrics is not None:
                log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_train_metrics)
                result.train_metrics_clientapp[current_round] = agg_train_metrics

            # -----------------------------------------------------------------
            # --- EVALUATION (SERVERAPP-SIDE) ---------------------------------
            # -----------------------------------------------------------------

            # Centralized evaluation
            if evaluate_fn:
                log(INFO, "Global evaluation")
                res = evaluate_fn(current_round, arrays)
                log(INFO, "\t└──> MetricRecord: %s", res)
                if res is not None:
                    result.evaluate_metrics_serverapp[current_round] = res

        use_time = time.time() - t_start
        log(INFO, "")
        log(INFO, "Strategy execution finished in %.2fs", use_time)
        log(INFO, "")
        log(INFO, "Final results:")
        log(INFO, "")
        for line in io.StringIO(str(result)):
            log(INFO, "\t%s", line.strip("\n"))
        log(INFO, "")

        return result, use_time
