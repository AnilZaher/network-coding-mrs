from collections import deque

def selective_repeat_arq(packet_series, erasure_series, RTT, T, window_size):
    time = 0
    packet_id = 0
    
    # Make sure one-hop case is also shaped as (num_hops, time)
    if erasure_series.ndim == 1:
        erasure_series = erasure_series.reshape(1, -1) 
    
    # Multi-hop setup: one erasure list per hop
    num_hops = erasure_series.shape[0]
        
    # Sender side
    sender_buffer = deque()     
    in_flight = {}              # pid -> last_send_time
    acked_by_sender = set()     # Sender's local knowledge from feedback
    base = 0                    # w_min: lowest unacknowledged ID
    
    feedback_channel = {}       # Simulated feedback path 
    # Receiver side
    received_pool = {}          # pid -> actual_arrival_timestamp
    next_to_deliver = 0         
    decoding_times = []         

    
    # Effective Delay Constants for one hop
    HOP_PROP_DELAY = (RTT // 2) + 1 
    # End-to-End Ack Delay the 2*number_of_hops is acounting for processing times at each hop for the infromation packet and the feedback packet. The 2 is because there are two processing times per hop, one for the information packet and one for the feedback packet
    PROP_DELAY = HOP_PROP_DELAY * num_hops
    ACK_DELAY = (RTT + 2) * num_hops      
      

    while time < T:
        # 1. New packets arrive from Source
        if time < len(packet_series) and packet_series[time] == 1:
            sender_buffer.append(packet_id)
            packet_id += 1

        # 2. Process Feedback (Sender side)
        if time in feedback_channel:
            for pid in feedback_channel[time]:
                acked_by_sender.add(pid)
                # Once acked, it's no longer "in flight"
                if pid in in_flight: del in_flight[pid]
            del feedback_channel[time]

        # 3. Update Window Base (w_min)
        while base in acked_by_sender:
            base += 1

        # 4. Handle Timeouts (Retransmission Logic)
        for pid, send_time in list(in_flight.items()):
            if time >= send_time + ACK_DELAY:
                # If timeout passed and no ACK reached sender, mark for retry
                if pid not in acked_by_sender:
                    sender_buffer.appendleft(pid)
                del in_flight[pid]

        # 5. Robust Transmission Check (One packet per slot)
        # Condition A: Room in the window (count of outstanding packets < W)
        # Condition B: Packet sequence number is within the valid range [base, base + W)
        # Condition C: Packet is not already currently in flight
        if sender_buffer:
            pid = sender_buffer[0]
            outstanding_count = len(in_flight)
            
            if (outstanding_count < window_size and 
                base <= pid < base + window_size and 
                pid not in in_flight):
                
                # Valid to send
                sender_buffer.popleft()
                in_flight[pid] = time
                
                # Forward Channel Erasure Check
                if all(time+(HOP_PROP_DELAY)*hop < len(erasure_series[hop]) and erasure_series[hop][time+(HOP_PROP_DELAY)*hop] == 0 for hop in range(num_hops)):
                    received_pool[pid] = time + PROP_DELAY
                    
                    # Receiver sends ACK back
                    ack_time = time + ACK_DELAY
                    feedback_channel.setdefault(ack_time, []).append(pid)

        # 6. In-Order Delivery (Receiver side)
        while next_to_deliver in received_pool:
            arrival = received_pool[next_to_deliver]
            if time >= arrival:
                decoding_times.append(time)
                next_to_deliver += 1
            else:
                break

        time += 1

    return decoding_times