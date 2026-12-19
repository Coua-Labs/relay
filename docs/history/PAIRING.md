# Pair a shared SE-315 session

Install the matching Feature 4 package from the private release. The Feature 3.1 worker image is retained. Existing Feature 3.1 jobs can still use their original invites and resume with the existing coordinator pin.

## Host a shared session

1. Open SE-315 and select **Host a shared session**. Select the prepared artifact folder if the app has not saved it yet.
2. Click **Start shared session**. After the coordinator starts, click **Copy pairing link** once. Send the copied item privately to your guest.
3. Watch for **Guest slot enrolled** and the guest worker in the job screen. An unused pairing link expires after 30 minutes. **Regenerate link** invalidates the previous code. **Revoke unused link** disables it. After enrollment, the guest belongs to the existing slot.

On Windows, a new host defaults to private Tailscale Serve. Sign in to your own account and enable HTTPS certificates if Tailscale asks. If your friend is outside your tailnet, use the host device’s **Machines → Share → Copy invite link** in Tailscale. Paste the authorized device-share link in the password field under **Advanced** before starting. The copied SE-315 item then carries both handoffs. Device sharing uses the host device’s private HTTPS endpoint. A conflicting existing Serve configuration requires choosing the intended private route in Advanced. [Tailscale device sharing](https://tailscale.com/docs/features/sharing)

For a prepared VM lab, keep the private HTTPS relay and reverse SSH forwarding active. The route must make sense from the guest and its Docker container. Configure the guest-visible origin, host coordinator port and trusted PEM once in Advanced. The app can also read a lab-provisioned `private/route.json` in its application state directory. Its fields are `endpoint`, `port` and `ca`, with the PEM set as an absolute local path. After a guest connects, the app remembers the working route. The pairing code carries the certificate for that route. An unreachable route leaves the code unused.

## Lend my GPU

On Windows, open the installer on an x64 PC with an NVIDIA GPU. The shipped GPU check requires driver 572.61 or newer and 3 GiB free VRAM. Start Docker Desktop in Linux container mode using WSL2. The app guides missing WSL2, Docker and Tailscale setup. Windows owner approval, a WSL restart and Tailscale sign-in can still be required. Allow 20 GiB on the Docker storage volume for a cold start. Without a cache or verified preload, the guest downloads about 5.01 GB of pinned image, model and metadata plus assigned training inputs. A loaded pinned image reduces that download by about 4.01 GB. See [installer prerequisites and storage](../../installer/README.md#disk-and-retries).

1. Open SE-315, select **Lend my GPU**, and paste the private pairing link. The app previews the host, workload, number of updates, expiry and estimated remaining assets. Select a GPU if the PC has more than one.
2. If prompted on Windows, sign in to Tailscale with your own account. Select **Open Tailscale device share** if the host included it, and accept the share in your browser using the same account. Return to SE-315 and retry the same preview. Account sign-in and device-share acceptance are manual.
3. Click **Lend when free**. The app checks assets and connectivity from the pinned worker container before it redeems the link. It saves enrollment locally and starts CUDA after the selected GPU is available. Leave the machine awake with Docker running. [Availability rules and owner controls](LENDING.md)
4. To leave, click **Stop lending**. Reopen SE-315 and use **Rejoin saved job** to continue the same unfinished job. If the connection drops as enrollment completes, use that same button. Retrying keeps the original guest slot.

If the first download outlasts the unused link, ask the host to regenerate it. Verified downloads are reused. The expiry applies before enrollment. After enrollment, rejoining the unfinished job uses the saved credential.

The code and saved enrollment belong in the app’s private state and your private conversation. The installer, screenshots and timing reports can be shared separately. Job plans, receipts and optimizer checkpoints continue to use the existing training protocol.
